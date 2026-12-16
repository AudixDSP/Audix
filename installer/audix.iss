#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef AppFileVersion
  #define AppFileVersion "0.0.0.0"
#endif

[Setup]
AppId={{B3D8BE4D-5664-4C13-8B18-1A6A8E91BDF5}
AppName=Audix
AppVersion={#AppVersion}
AppVerName=Audix {#AppVersion}
VersionInfoVersion={#AppFileVersion}
AppPublisher=AudixDSP
AppPublisherURL=https://github.com/AudixDSP/Audix
AppSupportURL=https://github.com/AudixDSP/Audix/issues
AppUpdatesURL=https://github.com/AudixDSP/Audix/releases
SetupIconFile=..\assets\icons\app_icon.ico
UninstallDisplayIcon={app}\Audix.exe
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DefaultDirName={autopf}\Audix
DefaultGroupName=Audix
DisableProgramGroupPage=yes
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll
RestartApplications=no
OutputDir=..\dist\installer
OutputBaseFilename=Audix-Setup

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "..\dist\Audix\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\Audix"; Filename: "{app}\Audix.exe"
Name: "{autodesktop}\Audix"; Filename: "{app}\Audix.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Audix.exe"; Description: "{cm:LaunchProgram,Audix}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\Audix.exe"; Flags: nowait skipifnotsilent; Check: ShouldRelaunchAfterSilentUpdate

[Code]
function ShouldRelaunchAfterSilentUpdate: Boolean;
begin
  Result := WizardSilent and (Pos('/RELAUNCH', Uppercase(GetCmdTail)) > 0);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  UserDataDir: string;
begin
  if (CurUninstallStep = usPostUninstall) and (not UninstallSilent) then
  begin
    UserDataDir := ExpandConstant('{userappdata}\Audix');
    if DirExists(UserDataDir) then
    begin
      if MsgBox(
        'Do you want to remove your Audix settings, presets, voiceprints, and downloaded AI models in:' + #13#10 +
        UserDataDir + #13#10#13#10 +
        'Click No to keep your data for future installations.',
        mbConfirmation,
        MB_YESNO or MB_DEFBUTTON2
      ) = IDYES then
      begin
        DelTree(UserDataDir, True, True, True);
      end;
    end;
  end;
end;
