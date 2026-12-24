[Setup]
AppId=EcommerceReviewTool.HAR
AppName=이커머스 후기 분석
AppVersion=1.0.0
DefaultDirName={localappdata}\Programs\ReviewTool
DefaultGroupName=이커머스 후기 분석
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64os
ArchitecturesInstallIn64BitMode=x64os
MinVersion=10.0
UninstallDisplayIcon={app}\Windows-Review-Tool.exe
OutputDir=out
OutputBaseFilename=Setup
Compression=lzma2/fast
SolidCompression=no
DiskSpanning=no
WizardStyle=modern

[Files]
Source: "app\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\이커머스 후기 분석"; Filename: "{app}\Windows-Review-Tool.exe"; WorkingDir: "{app}"

[Run]
Filename: "{app}\Windows-Review-Tool.exe"; WorkingDir: "{app}"; Description: "이커머스 후기 분석 열기"; Flags: nowait postinstall skipifsilent
