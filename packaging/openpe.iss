; Inno Setup script for the Windows installer.  Build (after packaging/build_exe.py):
;   iscc /DMyAppVersion=0.3.0 packaging\openpe.iss        ->  dist\OpenPE-0.3.0-setup.exe
#ifndef MyAppVersion
  #define MyAppVersion "0.3.0"
#endif

[Setup]
AppId={{8F3C2A57-5B1E-4C0B-9D2E-0A5E00000001}
AppName=OpenPE
AppVersion={#MyAppVersion}
AppPublisher=OpenPE
AppPublisherURL=https://github.com/sujoysamaddar/sujoysamaddar
DefaultDirName={autopf}\OpenPE
DefaultGroupName=OpenPE
DisableProgramGroupPage=yes
OutputDir=..\dist
OutputBaseFilename=OpenPE-{#MyAppVersion}-setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
WizardStyle=modern
UninstallDisplayName=OpenPE {#MyAppVersion}
LicenseFile=..\LICENSE
ChangesEnvironment=yes

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut to the schematic editor"; GroupDescription: "Shortcuts:"
Name: "addtopath"; Description: "Add OpenPE to the &PATH (use the `openpe` command in any terminal)"; GroupDescription: "Command line:"

[Files]
Source: "..\dist\openpe\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{group}\OpenPE Schematic Editor"; Filename: "{app}\openpe.exe"; Parameters: "editor"; WorkingDir: "{userdocs}"; Comment: "Drag-and-drop circuit editor (opens in your browser)"
Name: "{group}\OpenPE Studio"; Filename: "{app}\openpe.exe"; Parameters: "gui"; WorkingDir: "{userdocs}"; Comment: "Desktop GUI"
Name: "{group}\OpenPE command prompt"; Filename: "{cmd}"; Parameters: "/k set PATH={app};%PATH% && echo Try: openpe examples %USERPROFILE%\openpe-examples"; WorkingDir: "{userdocs}"
Name: "{group}\Uninstall OpenPE"; Filename: "{uninstallexe}"
Name: "{autodesktop}\OpenPE Editor"; Filename: "{app}\openpe.exe"; Parameters: "editor"; WorkingDir: "{userdocs}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Check: NeedsAddPath(ExpandConstant('{app}')); Tasks: addtopath

[Run]
Filename: "{app}\openpe.exe"; Parameters: "editor"; Description: "Start the schematic editor now"; Flags: postinstall nowait skipifsilent unchecked

[Code]
function NeedsAddPath(Param: string): Boolean;
var
  OrigPath: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', OrigPath) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Param) + ';', ';' + Uppercase(OrigPath) + ';') = 0;
end;
