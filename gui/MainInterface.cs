// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using UILayout;

namespace NamTrainerGui
{
    /// <summary>
    /// Picks the files and channel count, runs nam-cpu-trainer with them, and shows what it prints.
    /// </summary>
    public class MainInterface : VerticalStack
    {
        enum ERun
        {
            Train,
            Benchmark,	// --benchmark: no files, no model written
            Tune		// --tune: the same, and no epochs
        }

        // The most characters a path box takes
        const int MaxPathLength = 1024;

        // The lines the trainer's --tune prints around its report
        const string TuningReportStart = "=== nam-cpu-trainer tuning report ===";
        const string TuningReportEnd = "=== end of report ===";

        static readonly string TrainerExeName = OperatingSystem.IsWindows() ? "nam-cpu-trainer.exe" : "nam-cpu-trainer";

        string saveFile;

        GuiOptions options;

        // The metadata for the models trained, by key: the remembered fields (also in the options), and those for this
        // session only
        Dictionary<string, string> metadata;

        TextBox trainerPathBox;
        TextBox inputPathBox;
        TextBox outputPathBox;
        DropDown<string> channelsDropDown;
        TextBox epochsBox;
        DropDown<string> trainOnDropDown;
        string shownTrainerVersion;
        string shownTrainerCopyright;

        /// <summary>
        /// Called with the trainer's version and copyright line (either may be null) as its output gives them, for the
        /// window title.
        /// </summary>
        public Action<string, string> TrainerInfoAction { get; set; }

        SwipeList logList;
        List<string> logLines = new();
        bool logChanged;

        SummaryPanel summaryPanel;
        GraphPanel graphPanel;
        TrainingSummary summary = new();
        bool summaryChanged;
        Stopwatch runTime = new();

        TextButton trainButton;
        TextButton benchmarkButton;
        TextButton tuneButton;
        TextButton copyReportButton;
        TextBlock statusText;

        // Written by the process's output threads, taken by the UI thread in HandleInput
        ConcurrentQueue<string> pendingLines = new();

        Process trainerProcess;
        string stopFilePath;
        string modelPath;
        ERun currentRun;	// what the running trainer is doing
        bool trainAfterTuning;
        bool tuningOutOfDate;	// the trainer said it ignored the saved results
        string tuningReport;	// from the last finished tuning, or null
        volatile bool trainerExited;
        bool stopRequested;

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

            // Null if the file says so
            options.RememberedMetadata ??= new();
            options.Metadata ??= new();

            metadata = new Dictionary<string, string>(options.Metadata);

            options.TrainerPath = FindNewestTrainer(options.TrainerPath) ?? "";
        }

        void SaveOptions()
        {
            try
            {
                options.Save(saveFile);
            }
            catch { }
        }

        // The most recently built trainer: the saved one, one next to this app (as in a release), or one in a build folder
        // above it (when run from the source tree). Null if there is none.
        static string FindNewestTrainer(string savedPath)
        {
            List<string> found = new List<string>();

            if (!string.IsNullOrEmpty(savedPath) && File.Exists(savedPath))
                found.Add(savedPath);

            string dir = AppContext.BaseDirectory;

            while (!string.IsNullOrEmpty(dir))
            {
                foreach (string candidate in new[] { TrainerExeName, Path.Combine("build", "Release", TrainerExeName), Path.Combine("build", TrainerExeName) })
                {
                    string path = Path.Combine(dir, candidate);

                    if (File.Exists(path))
                        found.Add(path);
                }

                dir = Path.GetDirectoryName(dir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar));
            }

            string newest = null;
            DateTime newestTime = DateTime.MinValue;

            foreach (string path in found)
            {
                DateTime time = File.GetLastWriteTimeUtc(path);

                if (time > newestTime)
                {
                    newest = path;
                    newestTime = time;
                }
            }

            return newest;
        }

        UIElement SettingsSection()
        {
            VerticalStack stack = new VerticalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 5
            };

            stack.Children.Add(FileRow("Input (DI) file:", options.InputPath, out inputPathBox, SelectInput));
            stack.Children.Add(FileRow("Output (captured) file:", options.OutputPath, out outputPathBox, SelectOutput));
            stack.Children.Add(FileRow("Trainer:", options.TrainerPath, out trainerPathBox, SelectTrainer));

            channelsDropDown = new DropDown<string>()
            {
                HorizontalAlignment = EHorizontalAlignment.Left,
                VerticalAlignment = EVerticalAlignment.Center,
                DesiredWidth = 200
            };

            // Every channel count the trainer supports, and NAM's standard packed A2
            List<(string, string)> channelChoices = new()
            {
                ("1 channel", "1"),
                ("2 channels", "2"),
                ("3 channels", "3"),
                ("4 channels", "4"),
                ("8 channels", "8"),
                ("16 channels", "16"),
                ("Packed (3 + 8)", "3,8")
            };

            int selected = channelChoices.FindIndex(c => c.Item2 == options.Channels);

            // An unknown saved value gets the trainer's default, the packed model
            if (selected < 0)
                selected = channelChoices.FindIndex(c => c.Item2 == "3,8");

            channelsDropDown.SetItems(channelChoices, select: selected);

            channelsDropDown.SelectAction = delegate
            {
                options.Channels = channelsDropDown.Value;

                SaveOptions();
            };

            epochsBox = new TextBox(6)
            {
                HorizontalAlignment = EHorizontalAlignment.Left,
                DesiredWidth = 100,
                Prompt = "Epochs",
                EnterAction = delegate { ReadEpochs(showError: true); }
            };

            epochsBox.SetText(options.Epochs.ToString());

            // Channels, epochs and where to train on one row, each control right after its label (not in the file
            // rows' column)
            HorizontalStack modelStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 10
            };

            modelStack.Children.Add(new TextBlock("Channels:")
            {
                VerticalAlignment = EVerticalAlignment.Center
            });

            modelStack.Children.Add(channelsDropDown);

            modelStack.Children.Add(new TextBlock("Epochs:")
            {
                VerticalAlignment = EVerticalAlignment.Center,
                Margin = new LayoutPadding(20, 0, 0, 0)
            });

            modelStack.Children.Add(epochsBox);

            modelStack.Children.Add(new TextBlock("Train on:")
            {
                VerticalAlignment = EVerticalAlignment.Center,
                Margin = new LayoutPadding(20, 0, 0, 0)
            });

            trainOnDropDown = new DropDown<string>()
            {
                HorizontalAlignment = EHorizontalAlignment.Left,
                VerticalAlignment = EVerticalAlignment.Center,
                DesiredWidth = 120
            };

            // Auto: a discrete GPU in the trainer's GPU builds if there is one, otherwise the CPU
            List<(string, string)> trainOnChoices = new() { ("Auto", "auto"), ("GPU", "gpu"), ("CPU", "cpu") };

            int trainOnSelected = trainOnChoices.FindIndex(c => c.Item2 == options.TrainOn);

            trainOnDropDown.SetItems(trainOnChoices, select: Math.Max(trainOnSelected, 0));

            trainOnDropDown.SelectAction = delegate
            {
                options.TrainOn = trainOnDropDown.Value;

                SaveOptions();
            };

            modelStack.Children.Add(trainOnDropDown);

            modelStack.Children.Add(new TextButton("Metadata...")
            {
                VerticalAlignment = EVerticalAlignment.Center,
                Margin = new LayoutPadding(20, 0, 0, 0),
                ToolTip = "Name, author, gear and levels, written to the trained model",
                ClickAction = EditMetadata
            });

            stack.Children.Add(modelStack);

            return new Section(stack)
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch
            };
        }

        void EditMetadata()
        {
            MetadataDialog dialog = new MetadataDialog(metadata, options.RememberedMetadata, SetMetadata);

            Layout.Current.ShowPopup(dialog, closeOnOutsideClick: false, dimBehind: true);
        }

        // Takes the metadata from the dialog, saving only the remembered fields' values
        void SetMetadata(Dictionary<string, string> values, List<string> remembered)
        {
            metadata = values;

            options.RememberedMetadata = remembered;
            options.Metadata = new();

            foreach (string key in remembered)
            {
                if (values.TryGetValue(key, out string value))
                    options.Metadata[key] = value;
            }

            SaveOptions();
        }

        static HorizontalStack Row(string label, UIElement content)
        {
            HorizontalStack row = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 10
            };

            row.Children.Add(new TextBlock(label)
            {
                VerticalAlignment = EVerticalAlignment.Center,
                DesiredWidth = 220
            });

            row.Children.Add(content);

            return row;
        }

        HorizontalStack FileRow(string label, string path, out TextBox pathBox, Action selectAction)
        {
            HorizontalStack pathStack = new HorizontalStack()
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                ChildSpacing = 10
            };

            // The path can be typed (taken on Enter, when training starts, and on closing) or chosen with Select
            pathBox = new TextBox(MaxPathLength)
            {
                HorizontalAlignment = EHorizontalAlignment.Stretch,
                VerticalAlignment = EVerticalAlignment.Center,
                Prompt = "(none)",
                EnterAction = ReadPaths
            };

            pathBox.SetText(path);

            pathStack.Children.Add(pathBox);

            // At the right edge of the window
            pathStack.Children.Add(new TextButton("Select")
            {
                VerticalAlignment = EVerticalAlignment.Center,
                ClickAction = selectAction
            });

            return Row(label, pathStack);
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
                ClickAction = delegate { StartOrStop(ERun.Train); }
            };
            buttonStack.Children.Add(trainButton);

            // Times training on a generated signal (the trainer's --benchmark), with the model and "Train on" settings
            benchmarkButton = new TextButton("Benchmark")
            {
                ClickAction = delegate { StartOrStop(ERun.Benchmark); }
            };
            buttonStack.Children.Add(benchmarkButton);

            // Times the CPU against the GPU (the trainer's --tune): "Train on" Auto then uses the faster
            tuneButton = new TextButton("Tune")
            {
                ClickAction = delegate { StartOrStop(ERun.Tune); }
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

            statusText = new TextBlock("")
            {
                VerticalAlignment = EVerticalAlignment.Center
            };
            buttonStack.Children.Add(statusText);

            return buttonStack;
        }

        static string FolderOf(string path)
        {
            if (string.IsNullOrEmpty(path))
                return null;

            return Path.GetDirectoryName(path);
        }

        void SelectInput()
        {
            string path = Layout.Current.GetFile(FolderOf(options.InputPath), "Wave Files", "wav");

            if (string.IsNullOrEmpty(path))
                return;

            options.InputPath = path;
            inputPathBox.SetText(path);

            PathsChanged();
        }

        void SelectOutput()
        {
            // Default to the input's folder: captures are usually kept with it
            string path = Layout.Current.GetFile(FolderOf(options.OutputPath) ?? FolderOf(options.InputPath), "Wave Files", "wav");

            if (string.IsNullOrEmpty(path))
                return;

            options.OutputPath = path;
            outputPathBox.SetText(path);

            PathsChanged();
        }

        void SelectTrainer()
        {
            string path = Layout.Current.GetFile(FolderOf(options.TrainerPath), "nam-cpu-trainer", OperatingSystem.IsWindows() ? "exe" : "*");

            if (string.IsNullOrEmpty(path))
                return;

            options.TrainerPath = path;
            trainerPathBox.SetText(path);

            PathsChanged();
        }

        void PathsChanged()
        {
            UpdateContentLayout();

            SaveOptions();
        }

        void SetStatus(string text)
        {
            statusText.Text = text;

            UpdateContentLayout();
        }

        // Takes the paths typed in and saves them (they're checked when training starts)
        void ReadPaths()
        {
            options.InputPath = ReadPath(inputPathBox);
            options.OutputPath = ReadPath(outputPathBox);
            options.TrainerPath = ReadPath(trainerPathBox);

            SaveOptions();
        }

        // Without surrounding spaces or quotes (as in a path copied with Windows' "Copy as path")
        static string ReadPath(TextBox box)
        {
            return box.GetText().Trim().Trim('"');
        }

        // Takes the epochs typed in, if valid, and saves them. Returns whether they were valid.
        bool ReadEpochs(bool showError)
        {
            if (!int.TryParse(epochsBox.GetText().Trim(), out int epochs) || (epochs < 1))
            {
                if (showError)
                    Layout.Current.ShowContinuePopup("Epochs must be a whole number, 1 or more.");

                return false;
            }

            options.Epochs = epochs;

            SaveOptions();

            return true;
        }

        void StartOrStop(ERun run)
        {
            if (trainerProcess != null)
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
            return options.SuggestTuning && (options.TrainOn == "auto") && (tuningOutOfDate || !TuningResults.Cover(options.Channels));
        }

        void ShowTunePopup()
        {
            VerticalStack textStack = new VerticalStack() { ChildSpacing = 4 };

            textStack.Children.Add(new TextBlock("Run Tune first?"));
            textStack.Children.Add(new TextBlock("It finds out whether the CPU or the GPU trains faster on this computer, for each model size."));
            textStack.Children.Add(new TextBlock(tuningOutOfDate ? "The saved results are from before the GPU, its driver, or the trainer changed." : "There are no results for this model size yet."));
            textStack.Children.Add(new TextBlock("It usually takes under a minute, but longer on a slow computer."));

            InputDialog dialog = new InputDialog(textStack,
                new DialogInput
                {
                    Text = "Tune, Then Train",
                    Action = delegate
                    {
                        trainAfterTuning = true;

                        StartTraining(ERun.Tune);
                    },
                    CloseOnInput = true,
                    IsPrimary = true
                },
                new DialogInput
                {
                    Text = "Just Train",
                    Action = delegate { StartTraining(ERun.Train); },
                    CloseOnInput = true
                },
                new DialogInput
                {
                    Text = "Train, Don't Ask Again",
                    Action = delegate
                    {
                        options.SuggestTuning = false;

                        SaveOptions();

                        StartTraining(ERun.Train);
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

        // Tune's model sizes: the usual ones, so reports can be compared, and the chosen one
        string TuneChannels()
        {
            const string usual = "3,8,16";

            bool isUsual = options.Channels.Contains(',') || Array.IndexOf(usual.Split(','), options.Channels) >= 0;

            return isUsual ? usual : (usual + "," + options.Channels);
        }

        /// <summary>
        /// Starts the trainer: training on the input and output files, or timing it (Benchmark and Tune), which needs no
        /// files and writes no model. suggestTuning: before training, ask whether to tune first if there are no results.
        /// </summary>
        void StartTraining(ERun run, bool suggestTuning = false)
        {
            ReadPaths();

            if (!File.Exists(options.TrainerPath))
            {
                Layout.Current.ShowContinuePopup("Please select the nam-cpu-trainer program.");

                return;
            }

            if ((run == ERun.Train) && (!File.Exists(options.InputPath) || !File.Exists(options.OutputPath)))
            {
                Layout.Current.ShowContinuePopup("Please select the input and output files.");

                return;
            }

            if ((run != ERun.Tune) && !ReadEpochs(showError: true))
                return;

            if (suggestTuning && (run == ERun.Train) && ShouldSuggestTuning())
            {
                ShowTunePopup();

                return;
            }

            // The trainer refuses to start if the stop file is already there
            stopFilePath = Path.Combine(Path.GetTempPath(), "nam-trainer-gui-stop-" + Guid.NewGuid().ToString("N"));
            modelPath = (run == ERun.Train) ? Path.ChangeExtension(options.OutputPath, ".nam") : null;

            ProcessStartInfo startInfo = new ProcessStartInfo(options.TrainerPath)
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                WorkingDirectory = FolderOf((run == ERun.Train) ? options.OutputPath : options.TrainerPath)
            };

            // The trainer leaves out its warning about tuning: Train has its own popup for it
            startInfo.Environment["NCT_GUI"] = "1";

            if (run == ERun.Tune)
            {
                startInfo.ArgumentList.Add("--tune");
            }
            else if (run == ERun.Benchmark)
            {
                startInfo.ArgumentList.Add("--benchmark");
            }
            else
            {
                startInfo.ArgumentList.Add("--input");
                startInfo.ArgumentList.Add(options.InputPath);
                startInfo.ArgumentList.Add("--output");
                startInfo.ArgumentList.Add(options.OutputPath);

                foreach (MetadataField field in MetadataField.All)
                {
                    if (!metadata.TryGetValue(field.Key, out string value) || string.IsNullOrEmpty(value))
                        continue;

                    startInfo.ArgumentList.Add("--metadata");
                    startInfo.ArgumentList.Add(field.Key + "=" + value);
                }
            }

            startInfo.ArgumentList.Add("--channels");
            startInfo.ArgumentList.Add((run == ERun.Tune) ? TuneChannels() : options.Channels);

            // Tune compares the CPU and the GPU, and has no epochs to stop after
            if (run != ERun.Tune)
            {
                startInfo.ArgumentList.Add("--epochs");
                startInfo.ArgumentList.Add(options.Epochs.ToString());

                if (options.TrainOn == "gpu")
                    startInfo.ArgumentList.Add("--gpu");
                else if (options.TrainOn == "cpu")
                    startInfo.ArgumentList.Add("--cpu");

                startInfo.ArgumentList.Add("--stop-file");
                startInfo.ArgumentList.Add(stopFilePath);
            }

            logLines.Clear();
            pendingLines.Clear();

            summary.Clear();
            summary.MaxEpochs = options.Epochs;
            summaryChanged = true;

            AddLogLine("> " + Path.GetFileName(options.TrainerPath) + " " + string.Join(" ", startInfo.ArgumentList));

            Process process = new Process()
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true
            };

            process.OutputDataReceived += (sender, e) => { if (e.Data != null) pendingLines.Enqueue(e.Data); };
            process.ErrorDataReceived += (sender, e) => { if (e.Data != null) pendingLines.Enqueue(e.Data); };
            process.Exited += (sender, e) => trainerExited = true;

            trainerExited = false;
            stopRequested = false;

            try
            {
                process.Start();
            }
            catch (Exception ex)
            {
                process.Dispose();

                AddLogLine("Couldn't start the trainer: " + ex.Message);

                SetStatus("Failed to start");

                return;
            }

            // So the trainer goes when the GUI does, even when it's stopped in the debugger or killed
            string jobError = ChildProcessJob.Add(process);

            if (jobError != null)
                AddLogLine("Couldn't tie the trainer to the GUI (it may keep running if the GUI is killed): " + jobError);

            process.BeginOutputReadLine();
            process.BeginErrorReadLine();

            trainerProcess = process;
            currentRun = run;

            runTime.Restart();

            // Training after tuning keeps the report: the log no longer has it
            if (run == ERun.Tune)
                SetTuningReport(null);

            // The button that started it stops it, and the others are hidden until it's done
            TextButton runButton = run switch
            {
                ERun.Benchmark => benchmarkButton,
                ERun.Tune => tuneButton,
                _ => trainButton
            };

            foreach (TextButton button in new[] { trainButton, benchmarkButton, tuneButton })
                button.Visible = (button == runButton);

            runButton.Text = "Stop";

            SetStatus(run switch
            {
                ERun.Benchmark => "Benchmarking...",
                ERun.Tune => "Tuning... (best with nothing else running)",
                _ => "Training..."
            });
        }

        void StopTraining()
        {
            if (stopRequested)
                return;

            stopRequested = true;

            // Tuning saves nothing until it's done, so it can just be ended
            if (currentRun == ERun.Tune)
            {
                KillTraining();

                SetStatus("Stopping...");

                return;
            }

            // The trainer stops after the current epoch, keeping the best one so far, and writes the model
            try
            {
                File.WriteAllText(stopFilePath, "");
            }
            catch (Exception ex)
            {
                AddLogLine("Couldn't create the stop file: " + ex.Message);
            }

            SetStatus("Stopping after this epoch...");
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
            if ((trainerProcess == null) || (currentRun == ERun.Tune))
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
            if (trainerProcess == null)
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
            if (trainerProcess == null)
                return;

            try
            {
                if (!trainerProcess.HasExited)
                    trainerProcess.Kill(entireProcessTree: true);
            }
            catch { }

            DeleteStopFile();
        }

        void DeleteStopFile()
        {
            try
            {
                if (File.Exists(stopFilePath))
                    File.Delete(stopFilePath);
            }
            catch { }
        }

        // Shown at the next frame (HandleInput)
        void AddLogLine(string line)
        {
            logLines.Add(line);

            logChanged = true;
        }

        // A line from the trainer: logged, and read for the summary
        void AddTrainerLine(string line)
        {
            AddLogLine(line);

            if (line.StartsWith("Ignoring the saved --tune results"))
                tuningOutOfDate = true;

            if (summary.ParseLine(line))
                summaryChanged = true;
        }

        // Called every frame on the UI thread: takes the trainer's output and notices when it has finished
        public override void HandleInput(InputManager inputManager)
        {
            base.HandleInput(inputManager);

            while (pendingLines.TryDequeue(out string line))
            {
                AddTrainerLine(line);
            }

            if ((trainerProcess != null) && trainerExited)
                TrainingFinished();

            if (summaryChanged)
            {
                summaryChanged = false;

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
            if (runTime.Elapsed > TimeSpan.Zero)
                summaryPanel.SetElapsed(runTime.Elapsed);

            if (logChanged)
                ShowLogEnd();
        }

        void ShowLogEnd()
        {
            logChanged = false;

            // Reassigning the list updates the scroll bar for the new count
            logList.Items = logLines;

            logList.SetTopItem(logLines.Count);
        }

        void TrainingFinished()
        {
            // Exited can come before the last of the output: wait for it
            trainerProcess.WaitForExit();

            while (pendingLines.TryDequeue(out string line))
            {
                AddTrainerLine(line);
            }

            runTime.Stop();

            int exitCode = trainerProcess.ExitCode;

            trainerProcess.Dispose();
            trainerProcess = null;

            DeleteStopFile();

            summary.Finish(exitCode == 0, stopRequested);
            summaryChanged = true;

            if (currentRun == ERun.Tune)
            {
                TuningFinished(exitCode);
            }
            else if ((exitCode == 0) && (currentRun == ERun.Benchmark))
            {
                AddLogLine("Finished (benchmark: no model written)");

                SetStatus(stopRequested ? "Benchmark stopped" : "Benchmark finished");
            }
            else if (exitCode == 0)
            {
                AddLogLine("Finished. Model: " + modelPath);

                SetStatus(stopRequested ? "Stopped - model written" : "Finished");
            }
            else
            {
                AddLogLine("The trainer exited with code " + exitCode);

                SetStatus("Failed (exit code " + exitCode + ")");
            }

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
            if (trainAfterTuning && (currentRun == ERun.Tune))
            {
                trainAfterTuning = false;

                if (exitCode == 0)
                    StartTraining(ERun.Train);
            }
        }

        void TuningFinished(int exitCode)
        {
            if (exitCode == 0)
            {
                tuningOutOfDate = false;

                SetTuningReport(FindTuningReport());

                if (options.TrainOn is "gpu" or "cpu")
                    AddLogLine("Set \"Train on\" to Auto to train with these results");

                SetStatus("Tuning finished");
            }
            else if (stopRequested)
            {
                AddLogLine("Tuning stopped (nothing saved)");

                SetStatus("Tuning stopped");
            }
            else
            {
                AddLogLine("The trainer exited with code " + exitCode);

                SetStatus("Tuning failed (exit code " + exitCode + ")");
            }
        }

        // The report in the log, or null if there is none. Only the report: the line after it has a path, with the user's
        // name in it.
        string FindTuningReport()
        {
            int start = logLines.IndexOf(TuningReportStart);

            if (start < 0)
                return null;

            int end = logLines.IndexOf(TuningReportEnd, start);

            if (end < 0)
                return null;

            return string.Join("\n", logLines.GetRange(start, end - start + 1)) + "\n";
        }

        // Shows the Copy Report button if there is a report. The caller updates the layout (SetStatus does).
        void SetTuningReport(string report)
        {
            tuningReport = report;

            copyReportButton.Visible = (report != null);
        }

        void CopyTuningReport()
        {
            if (Layout.Current.SetClipboardText(tuningReport))
                AddLogLine("Tuning report copied to the clipboard");
            else
                Layout.Current.ShowContinuePopup("Couldn't copy the report to the clipboard.");
        }
    }
}
