// SPDX-FileCopyrightText: 2026 Mike Oliphant <oliphant@nostatic.org>
// SPDX-License-Identifier: GPL-3.0-only

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Threading;

namespace NamTrainerShared
{
    public enum ETrainerRun
    {
        Train,
        Benchmark,	// --benchmark: no files, no model written
        Tune		// --tune: the same, and no epochs
    }

    /// <summary>What changed in a <see cref="TrainerRunner"/>, for what shows it.</summary>
    [Flags]
    public enum ETrainerChanges
    {
        None = 0,
        Log = 1,
        Summary = 2,
        /// <summary>The run has ended.</summary>
        Finished = 4
    }

    /// <summary>
    /// Runs nam-cpu-trainer, one run at a time, and keeps its output and progress. It has no UI, so it can go on without
    /// one (a plugin's editor closing): call <see cref="Update"/> regularly while there is something to show, and show
    /// everything when starting to. The output waits in between.
    ///
    /// Use it from one thread at a time.
    /// </summary>
    public class TrainerRunner
    {
        // The lines the trainer's --tune prints around its report
        const string TuningReportStart = "=== nam-cpu-trainer tuning report ===";
        const string TuningReportEnd = "=== end of report ===";

        // Written by the process's output threads, taken by Update
        readonly ConcurrentQueue<string> pendingLines = new();

        readonly List<string> logLines = new();

        ETrainerChanges changes;

        Process process;
        string stopFilePath;
        volatile bool exited;

        // Stopwatch timestamps, 0 for none. The end is written by a process thread.
        long startTime;
        long endTime;

        /// <summary>Whether there is a run: until <see cref="Update"/> has noticed its end, and taken the last of its output.</summary>
        public bool IsRunning { get { return process != null; } }

        /// <summary>Whether the trainer itself is running, also when nothing calls <see cref="Update"/>. For any thread.</summary>
        public bool IsProcessRunning { get { return (process != null) && !exited; } }

        /// <summary>What the trainer is doing, or did last.</summary>
        public ETrainerRun CurrentRun { get; private set; }

        /// <summary>Whether <see cref="Stop"/> was called for this run.</summary>
        public bool StopRequested { get; private set; }

        /// <summary>The last finished run's exit code: 0 if it worked, also when it was stopped after an epoch.</summary>
        public int ExitCode { get; private set; }

        /// <summary>The model a training run writes. Null for the others.</summary>
        public string ModelPath { get; private set; }

        /// <summary>The run's progress, from the trainer's output.</summary>
        public TrainingSummary Summary { get; } = new();

        /// <summary>The trainer's output, and what was added with <see cref="AddLogLine"/>. Always the same list.</summary>
        public List<string> LogLines { get { return logLines; } }

        /// <summary>The report of the last finished tuning, or null.</summary>
        public string TuningReport { get; private set; }

        /// <summary>The trainer said it ignored the saved tuning results, and there are no newer ones.</summary>
        public bool TuningOutOfDate { get; private set; }

        /// <summary>How long the run has taken: zero before the first one, and no longer changing once it has ended.</summary>
        public TimeSpan Elapsed
        {
            get
            {
                if (startTime == 0)
                    return TimeSpan.Zero;

                long end = Volatile.Read(ref endTime);

                return Stopwatch.GetElapsedTime(startTime, (end != 0) ? end : Stopwatch.GetTimestamp());
            }
        }

        /// <summary>The priority the trainer runs at: lower it to keep what else is running (a DAW) responsive.</summary>
        public ProcessPriorityClass Priority { get; set; } = ProcessPriorityClass.Normal;

        /// <summary>
        /// Starts the trainer: training on the options' input and output files, or timing it (Benchmark and Tune), which
        /// needs no files and writes no model. The caller checks the options first. Returns false if it couldn't be started
        /// (the log says why).
        /// </summary>
        /// <param name="metadata">The trained model's metadata, by <see cref="MetadataField.Key"/>.</param>
        public bool Start(ETrainerRun run, GuiOptions options, IReadOnlyDictionary<string, string> metadata)
        {
            if (IsRunning)
                throw new InvalidOperationException("The trainer is already running");

            // The trainer refuses to start if the stop file is already there
            stopFilePath = Path.Combine(Path.GetTempPath(), "nam-trainer-gui-stop-" + Guid.NewGuid().ToString("N"));
            ModelPath = (run == ETrainerRun.Train) ? Path.ChangeExtension(options.OutputPath, ".nam") : null;

            ProcessStartInfo startInfo = CreateStartInfo(run, options, metadata);

            logLines.Clear();
            pendingLines.Clear();

            Summary.Clear();
            Summary.MaxEpochs = options.Epochs;
            changes |= ETrainerChanges.Summary;

            AddLogLine("> " + Path.GetFileName(options.TrainerPath) + " " + string.Join(" ", startInfo.ArgumentList));

            Process newProcess = new Process()
            {
                StartInfo = startInfo,
                EnableRaisingEvents = true
            };

            newProcess.OutputDataReceived += (sender, e) => { if (e.Data != null) pendingLines.Enqueue(e.Data); };
            newProcess.ErrorDataReceived += (sender, e) => { if (e.Data != null) pendingLines.Enqueue(e.Data); };

            newProcess.Exited += delegate
            {
                Volatile.Write(ref endTime, Stopwatch.GetTimestamp());

                exited = true;
            };

            exited = false;
            StopRequested = false;

            // Before it starts, as it may exit at once
            endTime = 0;
            startTime = Stopwatch.GetTimestamp();

            try
            {
                newProcess.Start();
            }
            catch (Exception ex)
            {
                newProcess.Dispose();

                startTime = 0;

                AddLogLine("Couldn't start the trainer: " + ex.Message);

                return false;
            }

            // So the trainer goes when this program does, even when it's stopped in the debugger or killed
            string jobError = ChildProcessJob.Add(newProcess);

            if (jobError != null)
                AddLogLine("Couldn't tie the trainer to this program (it may keep running if this one is killed): " + jobError);

            SetPriority(newProcess);

            newProcess.BeginOutputReadLine();
            newProcess.BeginErrorReadLine();

            process = newProcess;
            CurrentRun = run;

            // Training after tuning keeps the report: the log no longer has it
            if (run == ETrainerRun.Tune)
                TuningReport = null;

            return true;
        }

        void SetPriority(Process newProcess)
        {
            if (Priority == ProcessPriorityClass.Normal)
                return;

            // Not worth failing for (it may have exited already)
            try
            {
                newProcess.PriorityClass = Priority;
            }
            catch { }
        }

        ProcessStartInfo CreateStartInfo(ETrainerRun run, GuiOptions options, IReadOnlyDictionary<string, string> metadata)
        {
            ProcessStartInfo startInfo = new ProcessStartInfo(options.TrainerPath)
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                StandardOutputEncoding = Encoding.UTF8,
                StandardErrorEncoding = Encoding.UTF8,
                WorkingDirectory = Path.GetDirectoryName((run == ETrainerRun.Train) ? options.OutputPath : options.TrainerPath)
            };

            // The trainer leaves out its warning about tuning: that's up to what runs it (TuningOutOfDate, TuningResults)
            startInfo.Environment["NCT_GUI"] = "1";

            if (run == ETrainerRun.Tune)
            {
                startInfo.ArgumentList.Add("--tune");
            }
            else if (run == ETrainerRun.Benchmark)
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
            startInfo.ArgumentList.Add((run == ETrainerRun.Tune) ? TuneChannels(options.Channels) : options.Channels);

            // Tune compares the CPU and the GPU, and has no epochs to stop after
            if (run != ETrainerRun.Tune)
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

            return startInfo;
        }

        // Tune's model sizes: the usual ones, so reports can be compared, and the chosen one
        static string TuneChannels(string channels)
        {
            const string usual = "3,8,16";

            bool isUsual = channels.Contains(',') || Array.IndexOf(usual.Split(','), channels) >= 0;

            return isUsual ? usual : (usual + "," + channels);
        }

        /// <summary>
        /// Asks the trainer to stop after the current epoch: it keeps the best one so far, and writes the model. Tuning saves
        /// nothing until it's done, so it's just ended. Either way the run is over once Update says it has finished.
        /// </summary>
        public void Stop()
        {
            if (!IsRunning || StopRequested)
                return;

            StopRequested = true;

            if (CurrentRun == ETrainerRun.Tune)
            {
                Kill();

                return;
            }

            try
            {
                File.WriteAllText(stopFilePath, "");
            }
            catch (Exception ex)
            {
                AddLogLine("Couldn't create the stop file: " + ex.Message);
            }
        }

        /// <summary>
        /// Ends the run without waiting for it to write its model (when the program is closing).
        /// </summary>
        public void Kill()
        {
            if (!IsRunning)
                return;

            try
            {
                if (!process.HasExited)
                    process.Kill(entireProcessTree: true);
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

        /// <summary>Adds a line of the caller's to the log.</summary>
        public void AddLogLine(string line)
        {
            logLines.Add(line);

            changes |= ETrainerChanges.Log;
        }

        /// <summary>
        /// Takes the trainer's output and notices when it has finished. Returns what changed since the last call.
        /// </summary>
        public ETrainerChanges Update()
        {
            TakeOutput();

            if (IsRunning && exited)
                Finish();

            ETrainerChanges changed = changes;

            changes = ETrainerChanges.None;

            return changed;
        }

        void TakeOutput()
        {
            while (pendingLines.TryDequeue(out string line))
            {
                AddLogLine(line);

                if (line.StartsWith("Ignoring the saved --tune results"))
                    TuningOutOfDate = true;

                if (Summary.ParseLine(line))
                    changes |= ETrainerChanges.Summary;
            }
        }

        void Finish()
        {
            // Exited can come before the last of the output: wait for it
            process.WaitForExit();

            TakeOutput();

            ExitCode = process.ExitCode;

            process.Dispose();
            process = null;

            DeleteStopFile();

            Summary.Finish(ExitCode == 0, StopRequested);

            if ((ExitCode == 0) && (CurrentRun == ETrainerRun.Tune))
            {
                TuningOutOfDate = false;
                TuningReport = FindTuningReport();
            }
            else if (ExitCode == 0)
            {
                AddLogLine((CurrentRun == ETrainerRun.Benchmark) ? "Finished (benchmark: no model written)" : ("Finished. Model: " + ModelPath));
            }
            else if (StopRequested && (CurrentRun == ETrainerRun.Tune))
            {
                AddLogLine("Tuning stopped (nothing saved)");
            }
            else
            {
                AddLogLine("The trainer exited with code " + ExitCode);
            }

            changes |= ETrainerChanges.Summary | ETrainerChanges.Finished;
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
    }
}
