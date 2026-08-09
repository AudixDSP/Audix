import sys
import os
import threading
import ctypes
import platform
import queue
import numpy as np

try:
    import sounddevice as sd
except ImportError:
    print("Error: sounddevice module missing.")
    sys.exit(1)

try:
    import samplerate
except ImportError:
    # No fallback applied as per your previous requirements.
    # We strictly require 'samplerate' for artifact-free real-time DSP.
    print("Error: samplerate module missing. Please run: pip install samplerate")
    sys.exit(1)

# RNNoise strictly requires 48kHz and 10ms frames
TARGET_RATE = 48000
FRAME_MS = 10
RNNOISE_BLOCK_SIZE = int(TARGET_RATE * FRAME_MS / 1000) # Always 480

class RNNoiseEngine:
    # Wrapper for the native RNNoise C library
    def __init__(self):
        self._state = None
        self._load_lib()
        self._state = self._fn_create(None)
        if not self._state:
            raise RuntimeError("RNNoise init failed.")

        # Pre-allocate buffers for in-place float32 processing at 48kHz
        self._pcm_in = np.zeros(RNNOISE_BLOCK_SIZE, dtype=np.float32)
        self._pcm_out = np.zeros(RNNOISE_BLOCK_SIZE, dtype=np.float32)
        self._ptr_in = self._pcm_in.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._ptr_out = self._pcm_out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def _load_lib(self):
        # Load correct shared library based on OS and architecture
        sys_name = platform.system().lower()
        arch = platform.machine().lower()
        base_dir = os.path.dirname(os.path.abspath(__file__))

        if sys_name == "windows":
            rel_path = os.path.join("lib", "win", "x64", "rnnoise.dll")
        elif sys_name == "darwin":
            rel_path = os.path.join("lib", "mac", "librnnoise.dylib")
        elif sys_name == "linux":
            if "aarch64" in arch or "arm" in arch:
                rel_path = os.path.join("lib", "linux", "arm64", "librnnoise.so")
            else:
                rel_path = os.path.join("lib", "linux", "x64", "librnnoise.so")
        else:
            raise RuntimeError(f"Unsupported OS: {sys_name}")

        target_path = os.path.join(base_dir, rel_path)
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Library not found: {target_path}")

        lib = ctypes.CDLL(target_path)
        
        self._fn_create = getattr(lib, "rnnoise_create", getattr(lib, "_rnnoise_create", None))
        self._fn_process = getattr(lib, "rnnoise_process_frame", getattr(lib, "_rnnoise_process_frame", None))
        self._fn_destroy = getattr(lib, "rnnoise_destroy", getattr(lib, "_rnnoise_destroy", None))

        if not (self._fn_create and self._fn_process):
            raise RuntimeError("Required C-API functions not found.")

        self._fn_create.argtypes = [ctypes.c_void_p]
        self._fn_create.restype = ctypes.c_void_p

        self._fn_process.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        self._fn_process.restype = ctypes.c_float

        if self._fn_destroy:
            self._fn_destroy.argtypes = [ctypes.c_void_p]
            self._fn_destroy.restype = None

    def process(self, in_data: np.ndarray) -> tuple[np.ndarray, float]:
        if in_data.shape[0] != RNNOISE_BLOCK_SIZE:
            raise ValueError(
                f"RNNoiseEngine expects {RNNOISE_BLOCK_SIZE} samples, got {in_data.shape[0]}"
            )

        np.multiply(in_data, 32767.0, out=self._pcm_in)
        speech_prob = self._fn_process(self._state, self._ptr_out, self._ptr_in)
        out_data = np.empty(RNNOISE_BLOCK_SIZE, dtype=np.float32)
        np.multiply(self._pcm_out, 1.0 / 32767.0, out=out_data)
        return out_data, float(speech_prob)

    def reset(self):
        self.destroy()
        self._state = self._fn_create(None)
        if not self._state:
            raise RuntimeError("RNNoise init failed during reset.")

    def destroy(self):
        if hasattr(self, '_state') and self._state and hasattr(self, '_fn_destroy') and self._fn_destroy:
            try:
                self._fn_destroy(self._state)
            finally:
                self._state = None

    def __del__(self):
        try:
            self.destroy()
        except Exception:
            pass


class AudioController:
    # Manages audio processing logic, resampling architecture, and state
    def __init__(self, in_channels: int, out_channels: int, input_rate: float, output_rate: float,
                 input_block: int, output_block: int):
        self.input_channels = in_channels
        self.output_channels = out_channels
        self.channels = min(in_channels, out_channels)
        self.input_rate = float(input_rate)
        self.output_rate = float(output_rate)
        self.input_block = input_block
        self.output_block = output_block

        self.engines = [RNNoiseEngine() for _ in range(max(1, self.channels))]
        self.lock = threading.Lock()

        self.volume = 1.0
        self.last_volume = 1.0
        self.rnnoise_enabled = True
        self.vad_gate_enabled = False
        self.vad_threshold = 0.3
        self.force_mono = False

        self.input_to_48k = TARGET_RATE / self.input_rate
        self._48k_to_output = self.output_rate / TARGET_RATE

        self.multi_input_resampler = samplerate.Resampler('sinc_fastest', channels=self.channels or 1)
        self.multi_output_resampler = samplerate.Resampler('sinc_fastest', channels=self.channels or 1)
        self.mono_input_resampler = samplerate.Resampler('sinc_fastest', channels=1)
        self.mono_output_resampler = samplerate.Resampler('sinc_fastest', channels=1)

        self.input_queue = queue.Queue(maxsize=64)
        self.output_queue = queue.Queue(maxsize=64)

        self._pending_output = None
        self._pending_offset = 0
        self._mono_48k_buffer = np.zeros((0,), dtype=np.float32)
        self._multi_48k_buffer = np.zeros((0, self.channels), dtype=np.float32)

        self.running = threading.Event()
        self.running.set()
        self.worker = threading.Thread(target=self._processing_loop, daemon=True)
        self.worker.start()

    def stop(self):
        self.running.clear()
        try:
            self.input_queue.put_nowait(None)
        except queue.Full:
            self._drain_queue(self.input_queue)

        self.worker.join(timeout=2.0)

        for engine in self.engines:
            try:
                engine.destroy()
            except Exception:
                pass

    def _drain_queue(self, q):
        while q.full():
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def reset_state(self):
        for engine in self.engines:
            try:
                engine.reset()
            except Exception:
                pass

        self._mono_48k_buffer = np.zeros((0,), dtype=np.float32)
        self._multi_48k_buffer = np.zeros((0, self.channels), dtype=np.float32)
        self._pending_output = None
        self._pending_offset = 0

        while True:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                break

    def input_callback(self, indata, frames, time, status):
        if status:
            print("Input stream status:", status, file=sys.stderr)

        try:
            self.input_queue.put_nowait(indata.copy())
        except queue.Full:
            self._drain_queue(self.input_queue)
            try:
                self.input_queue.put_nowait(indata.copy())
            except queue.Full:
                pass

    def output_callback(self, outdata, frames, time, status):
        if status:
            print("Output stream status:", status, file=sys.stderr)

        outdata.fill(0.0)
        offset = 0

        while offset < frames:
            if self._pending_output is None or self._pending_offset >= self._pending_output.shape[0]:
                try:
                    self._pending_output = self.output_queue.get_nowait()
                    self._pending_offset = 0
                except queue.Empty:
                    break

            available = self._pending_output.shape[0] - self._pending_offset
            to_copy = min(frames - offset, available)
            outdata[offset:offset + to_copy, :] = self._pending_output[self._pending_offset:self._pending_offset + to_copy]
            self._pending_offset += to_copy
            offset += to_copy

        with self.lock:
            current_vol = self.volume

        if self.last_volume != current_vol:
            ramp = np.linspace(self.last_volume, current_vol, frames, dtype=np.float32)[:, None]
            outdata *= ramp
            self.last_volume = current_vol
        elif current_vol != 1.0:
            outdata *= current_vol

        np.clip(outdata, -1.0, 1.0, out=outdata)

    def _processing_loop(self):
        while self.running.is_set() or not self.input_queue.empty():
            try:
                in_chunk = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if in_chunk is None:
                break

            in_chunk = np.asarray(in_chunk, dtype=np.float32)
            if in_chunk.ndim == 1:
                in_chunk = in_chunk.reshape(-1, self.input_channels)

            with self.lock:
                enabled = self.rnnoise_enabled
                force_mono = self.force_mono

            if force_mono or self.input_channels == 1 or self.output_channels == 1:
                self._process_mono_path(in_chunk, enabled)
            else:
                self._process_multi_path(in_chunk, enabled)

    def _process_mono_path(self, chunk: np.ndarray, enabled: bool):
        if self.input_channels == 1:
            mono_input = chunk[:, 0]
        else:
            mono_input = np.mean(chunk, axis=1, dtype=np.float32)

        if self.input_rate != TARGET_RATE:
            mono_input = mono_input.reshape(-1, 1)
            resampled = self.mono_input_resampler.process(mono_input, self.input_to_48k, end_of_input=False)
            resampled = resampled[:, 0]
        else:
            resampled = mono_input

        self._mono_48k_buffer = np.concatenate((self._mono_48k_buffer, resampled))

        while self._mono_48k_buffer.shape[0] >= RNNOISE_BLOCK_SIZE:
            block = self._mono_48k_buffer[:RNNOISE_BLOCK_SIZE]
            self._mono_48k_buffer = self._mono_48k_buffer[RNNOISE_BLOCK_SIZE:]

            if enabled:
                processed, speech_prob = self.engines[0].process(block)
                if self.vad_gate_enabled and speech_prob < self.vad_threshold:
                    processed = np.zeros_like(processed)
            else:
                processed = block

            if self.output_rate != TARGET_RATE:
                native_out = self.mono_output_resampler.process(processed, self._48k_to_output, end_of_input=False)
            else:
                native_out = processed

            final = np.broadcast_to(native_out[:, None], (native_out.shape[0], self.output_channels)).astype(np.float32)
            

            try:
                self.output_queue.put_nowait(final)
            except queue.Full:
                self._drain_queue(self.output_queue)
                try:
                    self.output_queue.put_nowait(final)
                except queue.Full:
                    pass

    def _process_multi_path(self, chunk: np.ndarray, enabled: bool):
        work_in = chunk[:, : self.channels]
        if self.input_rate != TARGET_RATE:
            resampled = self.multi_input_resampler.process(work_in, self.input_to_48k, end_of_input=False)
        else:
            resampled = work_in

        if resampled.ndim == 1:
            resampled = resampled[:, None]

        self._multi_48k_buffer = (
            np.concatenate((self._multi_48k_buffer, resampled), axis=0)
            if self._multi_48k_buffer.size
            else resampled
        )

        while self._multi_48k_buffer.shape[0] >= RNNOISE_BLOCK_SIZE:
            block = self._multi_48k_buffer[:RNNOISE_BLOCK_SIZE]
            self._multi_48k_buffer = self._multi_48k_buffer[RNNOISE_BLOCK_SIZE:]

            if enabled:
                processed = np.zeros_like(block)
                speech_probs = []
                for ch in range(self.channels):
                    channel_out, speech_prob = self.engines[ch].process(block[:, ch])
                    processed[:, ch] = channel_out
                    speech_probs.append(speech_prob)

                avg_speech_prob = float(np.mean(speech_probs))
                all_below = all(prob < self.vad_threshold for prob in speech_probs)
                if self.vad_gate_enabled and (avg_speech_prob < self.vad_threshold or all_below):
                    processed = np.zeros_like(block)
            else:
                processed = block

            if self.output_rate != TARGET_RATE:
                native_out = self.multi_output_resampler.process(processed, self._48k_to_output, end_of_input=False)
            else:
                native_out = processed

            final = np.zeros((native_out.shape[0], self.output_channels), dtype=np.float32)
            final[:, : self.channels] = native_out
            if self.output_channels > self.channels:
                final[:, self.channels :] = final[:, :1]


            try:
                self.output_queue.put_nowait(final)
            except queue.Full:
                self._drain_queue(self.output_queue)
                try:
                    self.output_queue.put_nowait(final)
                except queue.Full:
                    pass

    def toggle_rnnoise(self):
        with self.lock:
            self.rnnoise_enabled = not self.rnnoise_enabled
            self.reset_state()

    def toggle_vad_gate(self):
        with self.lock:
            self.vad_gate_enabled = not self.vad_gate_enabled

    def toggle_mono(self):
        with self.lock:
            self.force_mono = not self.force_mono

    def adjust_volume(self, delta):
        with self.lock:
            self.volume = max(0.0, self.volume + delta)


def get_clean_device_list():
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    
    wasapi_index = next(i for i, api in enumerate(hostapis) if 'WASAPI' in api['name'])
    
    inputs = {}
    outputs = {}
    
    for i, dev in enumerate(devices):
        if dev['hostapi'] == wasapi_index:
            if dev['max_input_channels'] > 0:
                inputs[i] = dev['name']
            if dev['max_output_channels'] > 0:
                outputs[i] = dev['name']
                
    return inputs, outputs

def select_devices():
    inputs, outputs = get_clean_device_list()
    
    print("\n--- Devices ---")
    print("INPUTS:")
    for idx, name in inputs.items():
        print(f" [{idx}] {name}")
        
    in_idx = int(input("\nSelect Input ID: "))
    
    print("\nOUTPUTS:")
    for idx, name in outputs.items():
        print(f" [{idx}] {name}")
        
    out_idx = int(input("Select Output ID: "))
    
    return in_idx, out_idx

def render_menu(ctrl: AudioController):
    os.system('cls' if os.name == 'nt' else 'clear')
    print("================================")
    print(" AUDIO DSP CORE")
    print("================================")
    print(f" Channels: In {ctrl.input_channels}, Out {ctrl.output_channels}")
    print(f" Input Rate: {ctrl.input_rate:.0f}Hz, Output Rate: {ctrl.output_rate:.0f}Hz")
    print(f" [1] RNNoise: {'ON' if ctrl.rnnoise_enabled else 'OFF'}")
    print(f" [2] Noise Gate (VAD): {'ON' if ctrl.vad_gate_enabled else 'OFF'}")
    print(f" [3] Force Mono Mix: {'ON' if ctrl.force_mono else 'OFF'}")
    print(f" [+] Volume Up   [-] Volume Down")
    print(f"     Volume: {ctrl.volume:.1f}x")
    print(" [q] Quit")
    print("================================")

def run_cli(ctrl: AudioController):
    while True:
        render_menu(ctrl)
        choice = input("> ").strip().lower()
        
        if choice == 'q':
            break
        elif choice == '1':
            ctrl.toggle_rnnoise()
        elif choice == '2':
            ctrl.toggle_vad_gate()
        elif choice == '3':
            ctrl.toggle_mono()
        elif choice == '+':
            ctrl.adjust_volume(1.0)
        elif choice == '-':
            ctrl.adjust_volume(-1.0)

def main():
    try:
        in_dev, out_dev = select_devices()
    except Exception:
        print("Invalid selection.")
        sys.exit(1)

    try:
        # Query input and output devices separately
        in_info = sd.query_devices(in_dev)
        out_info = sd.query_devices(out_dev)
        in_channels = int(in_info['max_input_channels'])
        out_channels = int(out_info['max_output_channels'])
        in_rate = float(in_info['default_samplerate'])
        out_rate = float(out_info['default_samplerate'])

        if in_channels == 0 or out_channels == 0:
            raise ValueError("Selected devices must have at least 1 channel.")
    except Exception as e:
        print(f"Device Error: {e}")
        sys.exit(1)

    try:
        input_blocksize = int(round(in_rate * FRAME_MS / 1000))
        output_blocksize = int(round(out_rate * FRAME_MS / 1000))
        ctrl = AudioController(
            in_channels=in_channels,
            out_channels=out_channels,
            input_rate=in_rate,
            output_rate=out_rate,
            input_block=input_blocksize,
            output_block=output_blocksize,
        )
    except Exception as e:
        print(f"Init Error: {e}")
        sys.exit(1)

    try:
        input_stream = sd.InputStream(
            device=in_dev,
            samplerate=in_rate,
            blocksize=input_blocksize,
            dtype='float32',
            channels=in_channels,
            callback=ctrl.input_callback,
            latency='low',
        )

        output_stream = sd.OutputStream(
            device=out_dev,
            samplerate=out_rate,
            blocksize=output_blocksize,
            dtype='float32',
            channels=out_channels,
            callback=ctrl.output_callback,
            latency='low',
        )
    except Exception as e:
        print(f"Stream Error: {e}")
        ctrl.stop()
        sys.exit(1)

    try:
        with input_stream, output_stream:
            run_cli(ctrl)
    finally:
        ctrl.stop()

    print("Exited.")

if __name__ == "__main__":
    main()
    