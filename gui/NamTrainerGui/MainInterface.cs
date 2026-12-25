// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using NamTrainerShared;
using UILayout;

namespace NamTrainerGui
{
    /// <summary>
    /// Picks the files and channel count, runs nam-cpu-trainer with them, and shows what it prints.
    /// </summary>
    public class MainInterface : VerticalStack
    {
        const string ProgramName = "NAM CPU Trainer";

        const float LogoHeight = 96;

        // Lines up the file rows' boxes
        const float FileLabelWidth = 220;

        // The same for "Train" and "Stop", so nothing moves when it changes
        const float TrainButtonWidth = 100;

        // How often to check whether the files are there, while nothing runs
        const long CheckMilliseconds = 100;

        string saveFile;

        GuiOptions options;

        FileRow inputRow;
        FileRow outputRow;
        FileRow trainerRow;
        TrainingOptionsRow optionsRow;
        string shownTrainerVersion;
        string shownTrainerCopyright;

        /// <summary>
        /// Called with the trainer's version and copyright line (either may be null) as its output gives them, for the
        /// window title.
        /// </summary>
        public Action<string, string> TrainerInfoAction { get; set; }

        LogPanel logPanel;

        SummaryPanel summaryPanel;
        GraphPanel graphPanel;

        ActionButton trainButton;
        TextButton benchmarkButton;
        TextButton tuneButton;
        TextButton copyReportButton;
        FittedTextBlock statusText;
        LevelBar progressBar;

        // How the last run ended: null before the first, and once a path changes after it
        string lastStatus;

        // The paths when their files were last looked for, and whether they were there
        string checkedInputPath;
        string checkedOutputPath;
        string checkedTrainerPath;
        bool haveInput;
        bool haveOutput;
        bool haveTrainer;
        long nextCheckTime;

        // Runs the trainer: this only shows what it's doing
        readonly TrainerRunner runner = new();

        bool trainAfterTuning;

        bool closePopupOpen;
        bool closeWhenFinished;

        /// <summary>
        /// Set when the window should close, for the app to do between frames (closing in the middle of one would take
        /// the graphics away from under it).
        /// </summary>
        public bool CloseWanted { get; private set; }

        /// <param name="settingsPath">The settings file to use, or null for the usual one
        /// (GuiOptions.json in <see cref="SettingsFolder"/>).</param>
        public MainInterface(string settingsPath)
        {
            HorizontalAlignment = EHorizontalAlignment.Stretch;
            VerticalAlignment = EVerticalAlignment.Stretch;
            Padding = new LayoutPadding(5);
            ChildSpacing = 5;
            BackgroundColor = Layout.Current.Theme.Background;

            LoadOptions(settingsPath);

            Children.Add(RunSection());

            Children.Add(SettingsSection());

            Children.Add(summaryPanel = new SummaryPanel());

            graphPanel = new GraphPanel();
            logPanel = new LogPanel();

            Children.Add(new VerticalSplitPanel(graphPanel, new Section(logPanel)));

            ShowReady();
        }

        void LoadOptions(string settingsPath)
        {
            saveFile = settingsPath ?? SettingsFolder.FilePath("GuiOptions.json");

            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(saveFile)));

                if (File.Exists(saveFile))
                    options = GuiOptions.Load(saveFile);
            }
            catch { }

            options ??= new GuiOptions();

            options.TrainerPath = TrainerFinder.FindNewest(options.TrainerPath, AppContext.BaseDirectory) ?? "";
        }

        void SaveOptions()
        {
            try
            {
                options.Save(saveFile);
            }
            catch { }
        }

        UIElement SettingsSection()
        {
            VerticalStack stack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 5
            };

            string programExtension = OperatingSystem.IsWindows() ? "exe" : "*";

            stack.Children.Add(inputRow = new FileRow("Input (DI) file:", options.InputPath, "Wave Files", "wav"));
            stack.Children.Add(outputRow = new FileRow("Output (captured) file:", options.OutputPath, "Wave Files", "wav"));
            stack.Children.Add(trainerRow = new FileRow("Trainer:", options.TrainerPath, "nam-cpu-trainer", programExtension));

            // Captures are usually kept with the input
            outputRow.DefaultFolder = delegate { return Path.GetDirectoryName(inputRow.FilePath); };

            foreach (FileRow row in new[] { inputRow, outputRow, trainerRow })
            {
                row.LabelWidth = FileLabelWidth;
                row.ChangedAction = PathsChanged;
            }

            stack.Children.Add(optionsRow = new TrainingOptionsRow(options, new Dictionary<string, string>(options.Metadata), SaveOptions));

            return new Section(stack)
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch
            };
        }

        // The logo, then what to run and how it's going, then the other buttons
        UIElement RunSection()
        {
            HorizontalStack header = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 20
            };

            header.Children.Add(new LogoButton(LogoHeight)
            {
                ToolTip = "About " + ProgramName,
                ClickAction = ShowAbout
            });

            VerticalStack runStack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            header.Children.Add(runStack);

            runStack.Children.Add(ButtonRow());

            // The room left under the buttons, with the status centered in it
            Dock statusDock = new Dock()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            runStack.Children.Add(statusDock);

            VerticalStack statusStack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Center,
                ChildSpacing = 4
            };
            statusDock.Children.Add(statusStack);

            statusStack.Children.Add(statusText = new FittedTextBlock()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                RequestTextWidth = false
            });

            statusStack.Children.Add(progressBar = new LevelBar()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch
            });

            VerticalStack sideButtons = new VerticalStack()
            {
                VerticalAlignment = EVerticalAlignment.Center,
                ChildSpacing = 8
            };
            header.Children.Add(sideButtons);

            sideButtons.Children.Add(new TextButton("Open Folder")
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ToolTip = "Open the output file's folder, where the model is written",
                ClickAction = OpenFolder
            });

            sideButtons.Children.Add(new TextButton("About")
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ClickAction = ShowAbout
            });

            return new Section(header);
        }

        UIElement ButtonRow()
        {
            HorizontalStack buttonStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Top,
                ChildSpacing = 10
            };

            trainButton = new ActionButton("Train", "Stop")
            {
                DesiredWidth = TrainButtonWidth,
                ClickAction = delegate { StartOrStop(ETrainerRun.Train); }
            };
            buttonStack.Children.Add(trainButton);

            // Times training on a generated signal (the trainer's --benchmark), with the model and "Train on" settings
            benchmarkButton = new TextButton("Benchmark")
            {
                ClickAction = delegate { StartOrStop(ETrainerRun.Benchmark); }
            };
            buttonStack.Children.Add(benchmarkButton);

            // Times the CPU against the GPU (the trainer's --tune): "Train on" Auto then uses the faster
            tuneButton = new TextButton("Tune")
            {
                ClickAction = delegate { StartOrStop(ETrainerRun.Tune); }
            };
            buttonStack.Children.Add(tuneButton);

            // Shown once tuning has finished, until it's run again
            copyReportButton = new TextButton("Copy Report")
            {
                Visible = false,
                ToolTip = "Copy the tuning report, to paste it somewhere else",
                ClickAction = CopyTuningReport
            };
            buttonStack.Children.Add(copyReportButton);

            return buttonStack;
        }

        void OpenFolder()
        {
            string folder = Path.GetDirectoryName(outputRow.FilePath);

            if (!Directory.Exists(folder))
            {
                Layout.Current.ShowContinuePopup("Please select the output file first: this opens its folder.");

                return;
            }

            try
            {
                // The system's file manager (xdg-open on Linux)
                Process.Start(new ProcessStartInfo(folder) { UseShellExecute = true })?.Dispose();
            }
            catch (Exception ex)
            {
                Layout.Current.ShowContinuePopup("Couldn't open the folder: " + ex.Message);
            }
        }

        void ShowAbout()
        {
            Layout.Current.ShowPopup(new AboutDialog(ProgramName, typeof(MainInterface).Assembly, "Copyright (c) 2026 Mike Oliphant",
                "https://github.com/mikeoliphant/nam-cpu-trainer",
                "Licensed under the GNU General Public License v3. It comes with no warranty."), closeOnOutsideClick: false, dimBehind: true);
        }

        void PathsChanged()
        {
            UpdateContentLayout();

            ReadPaths();
        }

        void SetStatus(string text)
        {
            lastStatus = text;
            statusText.Text = text;

            UpdateContentLayout();
        }

        // What training needs before it can start, or null
        string MissingText()
        {
            // Only when a path changes: on a network drive, looking can take long
            CheckFile(inputRow, ref checkedInputPath, ref haveInput);
            CheckFile(outputRow, ref checkedOutputPath, ref haveOutput);
            CheckFile(trainerRow, ref checkedTrainerPath, ref haveTrainer);

            if (!haveInput)
                return "Select the input file first";

            if (!haveOutput)
                return "Select the output file first";

            return haveTrainer ? null : "Select the nam-cpu-trainer program first";
        }

        void CheckFile(FileRow row, ref string checkedPath, ref bool exists)
        {
            string path = row.FilePath;

            if (path == checkedPath)
                return;

            checkedPath = path;
            exists = File.Exists(path);

            lastStatus = null;
        }

        // While nothing runs: whether training can start, and how the last run ended
        void ShowReady()
        {
            string missing = MissingText();

            trainButton.State = (missing == null) ? EActionState.Ready : EActionState.Unavailable;

            statusText.Text = lastStatus ?? missing ?? "Ready to train";
        }

        // Takes the paths typed in and saves them (they're checked when training starts)
        void ReadPaths()
        {
            options.InputPath = inputRow.FilePath;
            options.OutputPath = outputRow.FilePath;
            options.TrainerPath = trainerRow.FilePath;

            SaveOptions();
        }

        void StartOrStop(ETrainerRun run)
        {
            if (runner.IsRunning)
            {
                // Train is dimmed during the others
                if (run == runner.CurrentRun)
                    StopTraining();

                return;
            }

            if (run == ETrainerRun.Train)
            {
                // Looks for the files again: one may have been put in place, or removed, since
                checkedInputPath = null;
                checkedOutputPath = null;
                checkedTrainerPath = null;

                ShowReady();

                if (trainButton.State != EActionState.Ready)
                    return;
            }

            trainAfterTuning = false;

            StartTraining(run, suggestTuning: true);
        }

        // Results that are out of date are worth updating whatever "Train on" is set to. Without any, only Auto needs them.
        bool ShouldSuggestTuning()
        {
            if (!options.SuggestTuning)
                return false;

            return IsTuningOutOfDate() || ((options.TrainOn == "auto") && !TuningResults.Cover(options.Channels));
        }

        // The version can be compared before training. Another GPU or driver is only known once the trainer has said so.
        bool IsTuningOutOfDate()
        {
            return runner.TuningOutOfDate || TuningResults.IsOtherVersion(options.TrainerPath);
        }

        void ShowTunePopup()
        {
            VerticalStack textStack = new VerticalStack() { ChildSpacing = 4 };

            textStack.Children.Add(new TextBlock("Run Tune first?"));
            textStack.Children.Add(new TextBlock("It finds out whether the CPU or the GPU trains faster on this computer, for each model size."));
            textStack.Children.Add(new TextBlock(IsTuningOutOfDate() ? "The saved results are from before the GPU, its driver, or the trainer changed." : "There are no results for this model size yet."));
            textStack.Children.Add(new TextBlock("It usually takes under a minute, but longer on a slow computer."));

            if (options.TrainOn != "auto")
                textStack.Children.Add(new TextBlock("\"Train on\" is then set to Auto, to use the results. You can change it back afterwards."));

            InputDialog dialog = new InputDialog(textStack,
                new DialogInput
                {
                    Text = "Tune, Then Train",
                    Action = delegate
                    {
                        trainAfterTuning = true;

                        StartTraining(ETrainerRun.Tune);
                    },
                    CloseOnInput = true,
                    IsPrimary = true
                },
                new DialogInput
                {
                    Text = "Just Train",
                    Action = delegate { StartTraining(ETrainerRun.Train); },
                    CloseOnInput = true
                },
                new DialogInput
                {
                    Text = "Train, Don't Ask Again",
                    Action = delegate
                    {
                        options.SuggestTuning = false;

                        SaveOptions();

                        StartTraining(ETrainerRun.Train);
                    },
                    CloseOnInput = true
                },
                new DialogInput
                {
                    Text = "Cancel",
                    CloseOnInput = true,
                    IsCancel = true
                });

            Layout.Current.ShowPopup(dialog, closeOnOutsideClick: false, dimBehind: true);
        }

        /// <summary>
        /// Starts the trainer: training on the input and output files, or timing it (Benchmark and Tune), which needs no
        /// files and writes no model. suggestTuning: before training, ask whether to tune first if there are no results.
        /// </summary>
        void StartTraining(ETrainerRun run, bool suggestTuning = false)
        {
            ReadPaths();

            if (!File.Exists(options.TrainerPath))
            {
                Layout.Current.ShowContinuePopup("Please select the nam-cpu-trainer program.");

                return;
            }

            if ((run == ETrainerRun.Train) && (!File.Exists(options.InputPath) || !File.Exists(options.OutputPath)))
            {
                Layout.Current.ShowContinuePopup("Please select the input and output files.");

                return;
            }

            if ((run != ETrainerRun.Tune) && !optionsRow.ReadEpochs(showError: true))
                return;

            if (suggestTuning && (run == ETrainerRun.Train) && ShouldSuggestTuning())
            {
                ShowTunePopup();

                return;
            }

            if (!runner.Start(run, options, optionsRow.Metadata))
            {
                SetStatus("Failed to start");

                return;
            }

            ShowCopyReportButton();

            // The button that started it stops it. Until it's done, Train is dimmed for the others, and they're hidden.
            trainButton.State = (run == ETrainerRun.Train) ? EActionState.Running : EActionState.Unavailable;

            benchmarkButton.Visible = (run == ETrainerRun.Benchmark);
            tuneButton.Visible = (run == ETrainerRun.Tune);

            if (run == ETrainerRun.Benchmark)
                benchmarkButton.Text = "Stop";
            else if (run == ETrainerRun.Tune)
                tuneButton.Text = "Stop";

            SetStatus(run switch
            {
                ETrainerRun.Benchmark => "Benchmarking...",
                ETrainerRun.Tune => "Tuning... (best with nothing else running)",
                _ => "Training..."
            });
        }

        void StopTraining()
        {
            if (runner.StopRequested)
                return;

            runner.Stop();

            SetStatus((runner.CurrentRun == ETrainerRun.Tune) ? "Stopping..." : "Stopping after this epoch...");
        }

        /// <summary>
        /// The user asked to close the window. Returns true if it can close now. While training, it asks instead: close
        /// after this epoch (with the model written), close now (without it), or cancel; the first two set
        /// <see cref="CloseWanted"/>.
        /// </summary>
        public bool CanClose()
        {
            // Keeps paths typed but not yet entered
            ReadPaths();

            // Tuning has nothing to lose (closing ends it)
            if (!runner.IsRunning || (runner.CurrentRun == ETrainerRun.Tune))
                return true;

            if (!closePopupOpen)
                ShowClosePopup();

            return false;
        }

        void ShowClosePopup()
        {
            closePopupOpen = true;

            InputDialog dialog = new InputDialog(new TextBlock("Training is still running."),
                new DialogInput
                {
                    Text = "Close After This Epoch",
                    Action = CloseAfterEpoch,
                    CloseOnInput = true,
                    IsPrimary = true
                },
                new DialogInput
                {
                    Text = "Close Now",
                    Action = delegate
                    {
                        closePopupOpen = false;

                        CloseWanted = true;
                    },
                    CloseOnInput = true
                },
                new DialogInput
                {
                    Text = "Cancel",
                    Action = delegate { closePopupOpen = false; },
                    CloseOnInput = true,
                    IsCancel = true
                });

            Layout.Current.ShowPopup(dialog, closeOnOutsideClick: false, dimBehind: true);
        }

        // The trainer stops after this epoch and writes the model, then the window closes (TrainingFinished)
        void CloseAfterEpoch()
        {
            closePopupOpen = false;

            // It finished while the popup was open
            if (!runner.IsRunning)
            {
                CloseWanted = true;

                return;
            }

            closeWhenFinished = true;

            StopTraining();

            SetStatus("Closing after this epoch...");
        }

        /// <summary>
        /// Ends a training run without waiting for it to write its model (when the app is closing).
        /// </summary>
        public void KillTraining()
        {
            runner.Kill();
        }

        // Called every frame on the UI thread: takes the trainer's output and notices when it has finished
        public override void HandleInput(InputManager inputManager)
        {
            base.HandleInput(inputManager);

            ETrainerChanges changes = runner.Update();

            if (changes.HasFlag(ETrainerChanges.Finished))
                TrainingFinished();

            if (changes.HasFlag(ETrainerChanges.Summary))
            {
                TrainingSummary summary = runner.Summary;

                // Rows added for a new run make the panel taller: the log below it moves
                if (summaryPanel.Refresh(summary))
                    UpdateContentLayout();

                graphPanel.Refresh(summary);

                progressBar.Value = summary.Progress;

                if ((summary.TrainerVersion != shownTrainerVersion) || (summary.TrainerCopyright != shownTrainerCopyright))
                {
                    shownTrainerVersion = summary.TrainerVersion;
                    shownTrainerCopyright = summary.TrainerCopyright;

                    TrainerInfoAction?.Invoke(shownTrainerVersion, shownTrainerCopyright);
                }
            }

            // Once a run has started (it returns at once when the whole seconds haven't changed)
            if (runner.Elapsed > TimeSpan.Zero)
                summaryPanel.SetElapsed(runner.Elapsed);

            if (changes.HasFlag(ETrainerChanges.Log))
                logPanel.ShowLines(runner.LogLines);

            if (!runner.IsRunning && (Environment.TickCount64 >= nextCheckTime))
            {
                nextCheckTime = Environment.TickCount64 + CheckMilliseconds;

                ShowReady();
            }
        }

        void TrainingFinished()
        {
            bool succeeded = (runner.ExitCode == 0);

            // Before the status: a path changed during the run would clear it
            ShowReady();

            SetStatus(runner.CurrentRun switch
            {
                ETrainerRun.Tune when succeeded => "Tuning finished",
                ETrainerRun.Tune when runner.StopRequested => "Tuning stopped",
                ETrainerRun.Tune => "Tuning failed (exit code " + runner.ExitCode + ")",
                _ when !succeeded => "Failed (exit code " + runner.ExitCode + ")",
                ETrainerRun.Benchmark => runner.StopRequested ? "Benchmark stopped" : "Benchmark finished",
                _ => runner.StopRequested ? "Stopped - model written" : "Finished"
            });

            // Tune, Then Train: the popup said so
            if (succeeded && trainAfterTuning && (runner.CurrentRun == ETrainerRun.Tune))
                optionsRow.SetTrainOn("auto");

            if (succeeded && (runner.CurrentRun == ETrainerRun.Tune) && (options.TrainOn is "gpu" or "cpu"))
                runner.AddLogLine("Set \"Train on\" to Auto to train with these results");

            ShowCopyReportButton();

            benchmarkButton.Text = "Benchmark";
            tuneButton.Text = "Tune";

            benchmarkButton.Visible = true;
            tuneButton.Visible = true;

            UpdateContentLayout();

            if (closeWhenFinished)
            {
                CloseWanted = true;

                return;
            }

            // Tune, Then Train
            if (trainAfterTuning && (runner.CurrentRun == ETrainerRun.Tune))
            {
                trainAfterTuning = false;

                if (succeeded)
                    StartTraining(ETrainerRun.Train);
            }
        }

        // There is something to copy once tuning has finished, until it's run again. The caller updates the layout.
        void ShowCopyReportButton()
        {
            copyReportButton.Visible = (runner.TuningReport != null);
        }

        void CopyTuningReport()
        {
            if (Layout.Current.SetClipboardText(runner.TuningReport))
                runner.AddLogLine("Tuning report copied to the clipboard");
            else
                Layout.Current.ShowContinuePopup("Couldn't copy the report to the clipboard.");
        }
    }
}
