// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Generic;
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

        SwipeList logList;

        SummaryPanel summaryPanel;
        GraphPanel graphPanel;

        TextButton trainButton;
        TextButton benchmarkButton;
        TextButton tuneButton;
        TextButton copyReportButton;
        TextBlock statusText;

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

            Children.Add(SettingsSection());

            Children.Add(summaryPanel = new SummaryPanel());

            Children.Add(graphPanel = new GraphPanel());

            Children.Add(LogSection());

            Children.Add(ButtonRow());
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
            outputRow.DefaultFolder = delegate { return FileRow.FolderOf(inputRow.FilePath); };

            foreach (FileRow row in new[] { inputRow, outputRow, trainerRow })
                row.ChangedAction = PathsChanged;

            stack.Children.Add(optionsRow = new TrainingOptionsRow(options, new Dictionary<string, string>(options.Metadata), SaveOptions));

            return new Section(stack)
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch
            };
        }

        UIElement LogSection()
        {
            HorizontalStack logStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch,
                ChildSpacing = 4
            };

            logList = new SwipeList()
            {
                Font = Layout.Current.Theme.SmallFont,
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            logStack.Children.Add(logList);

            VerticalScrollBarWithArrows scrollBar = new VerticalScrollBarWithArrows()
            {
                VerticalAlignment = EVerticalAlignment.Stretch
            };
            logStack.Children.Add(scrollBar);

            // Items are given with the first output (ShowLogEnd), once the list has its size for the scroll bar
            logList.SetScrollBar(scrollBar.ScrollBar);

            return new Section(logStack)
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Stretch
            };
        }

        UIElement ButtonRow()
        {
            HorizontalStack buttonStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 10
            };

            trainButton = new TextButton("Train")
            {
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

            // Stretched, to have the button after it at the right edge
            statusText = new TextBlock("")
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Center
            };
            buttonStack.Children.Add(statusText);

            buttonStack.Children.Add(new TextButton("About")
            {
                ClickAction = ShowAbout
            });

            return buttonStack;
        }

        void ShowAbout()
        {
            Layout.Current.ShowPopup(new AboutDialog("NAM CPU Trainer", typeof(MainInterface).Assembly, "https://github.com/mikeoliphant/nam-cpu-trainer",
                "Licensed under the GNU General Public License v3. It comes with no warranty."));
        }

        void PathsChanged()
        {
            UpdateContentLayout();

            ReadPaths();
        }

        void SetStatus(string text)
        {
            statusText.Text = text;

            UpdateContentLayout();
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
                StopTraining();

                return;
            }

            trainAfterTuning = false;

            StartTraining(run, suggestTuning: true);
        }

        // Only Auto chooses by the results
        bool ShouldSuggestTuning()
        {
            return options.SuggestTuning && (options.TrainOn == "auto") && (runner.TuningOutOfDate || !TuningResults.Cover(options.Channels));
        }

        void ShowTunePopup()
        {
            VerticalStack textStack = new VerticalStack() { ChildSpacing = 4 };

            textStack.Children.Add(new TextBlock("Run Tune first?"));
            textStack.Children.Add(new TextBlock("It finds out whether the CPU or the GPU trains faster on this computer, for each model size."));
            textStack.Children.Add(new TextBlock(runner.TuningOutOfDate ? "The saved results are from before the GPU, its driver, or the trainer changed." : "There are no results for this model size yet."));
            textStack.Children.Add(new TextBlock("It usually takes under a minute, but longer on a slow computer."));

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

            // The button that started it stops it, and the others are hidden until it's done
            TextButton runButton = run switch
            {
                ETrainerRun.Benchmark => benchmarkButton,
                ETrainerRun.Tune => tuneButton,
                _ => trainButton
            };

            foreach (TextButton button in new[] { trainButton, benchmarkButton, tuneButton })
                button.Visible = (button == runButton);

            runButton.Text = "Stop";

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
                ShowLogEnd();
        }

        void ShowLogEnd()
        {
            // Reassigning the list updates the scroll bar for the new count
            logList.Items = runner.LogLines;

            logList.SetTopItem(runner.LogLines.Count);
        }

        void TrainingFinished()
        {
            bool succeeded = (runner.ExitCode == 0);

            SetStatus(runner.CurrentRun switch
            {
                ETrainerRun.Tune when succeeded => "Tuning finished",
                ETrainerRun.Tune when runner.StopRequested => "Tuning stopped",
                ETrainerRun.Tune => "Tuning failed (exit code " + runner.ExitCode + ")",
                _ when !succeeded => "Failed (exit code " + runner.ExitCode + ")",
                ETrainerRun.Benchmark => runner.StopRequested ? "Benchmark stopped" : "Benchmark finished",
                _ => runner.StopRequested ? "Stopped - model written" : "Finished"
            });

            if (succeeded && (runner.CurrentRun == ETrainerRun.Tune) && (options.TrainOn is "gpu" or "cpu"))
                runner.AddLogLine("Set \"Train on\" to Auto to train with these results");

            ShowCopyReportButton();

            trainButton.Text = "Train";
            benchmarkButton.Text = "Benchmark";
            tuneButton.Text = "Tune";

            trainButton.Visible = true;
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
