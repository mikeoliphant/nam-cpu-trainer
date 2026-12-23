; SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
; SPDX-License-Identifier: GPL-3.0-only

; nam-cpu-trainer's Windows installer (Inno Setup 6), built by the Release workflow, which passes:
;   AppVersion  the version (NamTrainerGui.csproj's, the same as the trainer's)
;   SourceDir   the assembled folder, as in the zip: the trainer, nam-eval, the GUI with its gui\ folder, README.txt,
;               LICENSE and THIRD-PARTY-NOTICES.txt
;   OutputDir   where the installer goes

#ifndef AppVersion
  #error AppVersion isn't defined: pass /DAppVersion=<version> (the Release workflow does).
#endif

[Setup]
AppId={{86C17FE1-71D4-4074-8D7A-1EA8CAB3E4EB}
AppName=NAM CPU Trainer
AppVersion={#AppVersion}
AppPublisher=Mike Oliphant
AppPublisherURL=https://github.com/mikeoliphant/nam-cpu-trainer
AppSupportURL=https://github.com/mikeoliphant/nam-cpu-trainer/issues
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DefaultDirName={autopf}\nam-cpu-trainer
DefaultGroupName=NAM CPU Trainer
DisableProgramGroupPage=yes
; For everyone (needs administrator rights) or just the current user, as chosen.
PrivilegesRequiredOverridesAllowed=dialog
SetupIconFile=..\gui\NamTrainerGui\Icon.ico
UninstallDisplayIcon={app}\NamTrainerGui.exe
UninstallDisplayName=NAM CPU Trainer
LicenseFile=..\LICENSE
Compression=lzma2
SolidCompression=yes
OutputDir={#OutputDir}
OutputBaseFilename=nam-cpu-trainer-{#AppVersion}-setup
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
; The GUI finds the trainer next to it, and its native libraries in gui\, so the layout is the zip's.
Source: "{#SourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\NAM CPU Trainer"; Filename: "{app}\NamTrainerGui.exe"; WorkingDir: "{app}"
Name: "{group}\Uninstall NAM CPU Trainer"; Filename: "{uninstallexe}"
Name: "{autodesktop}\NAM CPU Trainer"; Filename: "{app}\NamTrainerGui.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\NamTrainerGui.exe"; Description: "Start NAM CPU Trainer"; Flags: postinstall nowait skipifsilent
