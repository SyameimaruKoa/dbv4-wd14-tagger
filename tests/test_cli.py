import unittest
import contextlib
import io
import os
import sys
import tempfile
from unittest import mock

import embed_tags_universal as tagger
from embed_tags_universal import create_parser, runtime_cli_options


class CliShortOptionTests(unittest.TestCase):
    def test_ultra_is_the_default_profile(self):
        self.assertEqual(tagger.DEFAULT_CONFIG["model_profile"], "ultra")
        self.assertIn("★ultra", create_parser().format_help())

    def test_auto_provider_reuses_probed_runtime(self):
        for mode in ("standalone", "server"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                ready_file = os.path.join(directory, "ready")
                runtime = object()
                args = [
                    "tagger", "--provider", "ncnn", "--gpu",
                    "--auto-provider-ready-file", ready_file,
                ]
                if mode == "server":
                    args += ["--mode", "server"]
                else:
                    args += ["example.png"]
                with (
                    mock.patch.object(sys, "argv", args),
                    mock.patch.object(tagger, "load_runtime_model", return_value=runtime) as loader,
                    mock.patch.object(tagger, "process_images") as process,
                    mock.patch.object(tagger, "run_server") as server,
                ):
                    tagger.main()
                    self.assertTrue(os.path.isfile(ready_file))
                    self.assertEqual(loader.call_count, 1)
                    handler = server if mode == "server" else process
                    self.assertIs(handler.call_args.args[0].preloaded_runtime, runtime)

    def test_auto_provider_does_not_mark_failed_probe_as_ready(self):
        with tempfile.TemporaryDirectory() as directory:
            ready_file = os.path.join(directory, "ready")
            with (
                mock.patch.object(sys, "argv", [
                    "tagger", "--provider", "ncnn", "--gpu",
                    "--auto-provider-ready-file", ready_file, "example.png",
                ]),
                mock.patch.object(tagger, "load_runtime_model", side_effect=RuntimeError("probe failed")),
                self.assertRaises(SystemExit) as caught,
            ):
                tagger.main()
            self.assertEqual(caught.exception.code, 1)
            self.assertFalse(os.path.exists(ready_file))

    def test_auto_provider_access_failure_uses_distinct_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            ready_file = os.path.join(directory, "ready")
            with (
                mock.patch.object(sys, "argv", [
                    "tagger", "--provider", "intel", "--gpu",
                    "--auto-provider-ready-file", ready_file, "example.png",
                ]),
                mock.patch.object(
                    tagger, "load_runtime_model",
                    side_effect=tagger.ProfileAccessError("token expired"),
                ),
                self.assertRaises(SystemExit) as caught,
            ):
                tagger.main()
            self.assertEqual(caught.exception.code, tagger.PROFILE_ACCESS_EXIT_CODE)
            self.assertFalse(os.path.exists(ready_file))

    def test_ncnn_streaming_default_is_distinct_from_explicit_zero(self):
        self.assertIsNone(runtime_cli_options(create_parser().parse_args([]))['ncnn_part_size_mib'])
        args = create_parser().parse_args(['--ncnn-part-size-mib', '0'])
        self.assertEqual(runtime_cli_options(args)['ncnn_part_size_mib'], 0)

    def test_help_separates_inputs_values_and_switches(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as stopped:
            create_parser().parse_args(["--help"])
        self.assertEqual(stopped.exception.code, 0)
        help_text = output.getvalue()
        self.assertLess(help_text.index("処理時に必要な入力"), help_text.index("値を指定するオプション"))
        self.assertLess(help_text.index("値を指定するオプション"), help_text.index("値を指定しないスイッチ"))
        self.assertIn("★初期設定p", help_text)

    def test_all_python_cli_short_options(self):
        args = create_parser().parse_args([
            "-D", "client",
            "-Z",
            "-o",
            "-x",
            "-z",
            "-q", "0.42",
            "-g",
            "-b", "2",
            "-w", "3",
            "-f",
            "-r",
            "-m", "balanced",
            "-e", "owner/model",
            "-l", "model.onnx",
            "-y", "selected_tags.csv",
            "-j", "127.0.0.1",
            "-U", "p",
            "-ep", "cuda",
            "-gi", "1",
            "-di", "2",
            "-wi", "3",
            "-tv", "nvidia",
            "-od", "GPU.0",
            "-td", "/tmp/tensorrt",
            "-u", "5000",
            "-v", "4",
            "-a",
            "-d", "0.5",
            "-i",
            "images",
        ])

        self.assertEqual(args.mode, "client")
        self.assertTrue(args.no_tag)
        self.assertTrue(args.organize)
        self.assertTrue(args.wallgen_unsorted)
        self.assertTrue(args.no_report)
        self.assertEqual(args.thresh, 0.42)
        self.assertTrue(args.gpu)
        self.assertEqual(args.batch_size, 2)
        self.assertEqual(args.io_workers, 3)
        self.assertTrue(args.force)
        self.assertTrue(args.recursive)
        self.assertEqual(args.model_profile, "balanced")
        self.assertEqual(args.model_repo, "owner/model")
        self.assertEqual(args.model_file, "model.onnx")
        self.assertEqual(args.tags_file, "selected_tags.csv")
        self.assertEqual(args.host, "127.0.0.1")
        self.assertEqual(args.client_upload_mode, "p")
        self.assertEqual(args.provider, "cuda")
        self.assertEqual(args.gpu_index, 1)
        self.assertEqual(args.directml_device_index, 2)
        self.assertEqual(args.webgpu_device_index, 3)
        self.assertEqual(args.target_vendor, "nvidia")
        self.assertEqual(args.openvino_device, "GPU.0")
        self.assertEqual(args.tensorrt_lib_dir, "/tmp/tensorrt")
        self.assertEqual(args.port, 5000)
        self.assertEqual(args.sensitive_split_mode, 4)
        self.assertTrue(args.record_ratio)
        self.assertEqual(args.rating_thresh, 0.5)
        self.assertTrue(args.ignore_sensitive)
        self.assertEqual(args.images, ["images"])

    def test_wallgen_options(self):
        args = create_parser().parse_args(["--wallgen-unsorted", "--wallgen-move-min-rating", "R-17_2"])
        self.assertTrue(args.wallgen_unsorted)
        self.assertEqual(args.wallgen_move_min_rating, "R-17_2")

    def test_negative_short_switches(self):
        args = create_parser().parse_args(["-n", "-k", "-G", "-wg"])
        self.assertFalse(args.recursive)
        self.assertFalse(args.record_ratio)
        self.assertTrue(args.gen_config)
        self.assertTrue(args.webgpu)


    def test_low_memory_cli_overrides_parallel_settings(self):
        parser = create_parser()
        self.assertTrue(parser.parse_args(["-lm"]).low_memory)
        for mode in ("standalone", "server"):
            with self.subTest(mode=mode):
                cli_args = [
                    "tagger", "--mode", mode, "--low-memory",
                    "--batch-size", "4", "--io-workers", "2",
                ]
                if mode == "standalone":
                    cli_args.append("example.png")
                with (
                    mock.patch.object(sys, "argv", cli_args),
                    mock.patch.object(tagger, "process_images") as process,
                    mock.patch.object(tagger, "run_server") as server,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    tagger.main()
                    handler = server if mode == "server" else process
                    args = handler.call_args.args[0]
                    self.assertEqual(args.batch_size, 1)
                    self.assertEqual(args.io_workers, 0)

    def test_automatic_low_memory_controls_batch_size(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                reasons = ["専用VRAM 4.00 GiB < 8 GiB"] if enabled else []
                with (
                    mock.patch.object(sys, "argv", [
                        "tagger", "--provider", "intel", "--gpu",
                        "--batch-size", "4", "--io-workers", "2", "example.png",
                    ]),
                    mock.patch.object(tagger.memory_policy, "detect_low_memory",
                                      return_value=(enabled, reasons, 32 * 1024 ** 3, 4 * 1024 ** 3)),
                    mock.patch.object(tagger, "process_images") as process,
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    tagger.main()
                    args = process.call_args.args[0]
                    self.assertEqual(args.low_memory, enabled)
                    self.assertEqual(args.batch_size, 1 if enabled else 4)
                    self.assertEqual(args.io_workers, 0 if enabled else 2)

    def test_client_mode_skips_automatic_low_memory(self):
        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", [
                "tagger", "--mode", "client", "--host", "127.0.0.1",
                "--batch-size", "4", "--io-workers", "2", "example.png",
            ]),
            mock.patch.object(tagger.memory_policy, "detect_low_memory",
                              return_value=(True, ["RAM 15.02 GiB < 16 GiB"], 15 * 1024 ** 3, None)) as detect,
            mock.patch.object(tagger, "process_images") as process,
            contextlib.redirect_stdout(output),
        ):
            tagger.main()
            detect.assert_not_called()
            args = process.call_args.args[0]
            self.assertFalse(args.low_memory)
            self.assertEqual(args.batch_size, 4)
            self.assertEqual(args.io_workers, 2)
            self.assertNotIn("低メモリモードを自動有効化", output.getvalue())

    def test_client_mode_explicit_low_memory_is_inert_with_warning(self):
        output = io.StringIO()
        with (
            mock.patch.object(sys, "argv", [
                "tagger", "--mode", "client", "--host", "127.0.0.1", "--low-memory",
                "--batch-size", "4", "--io-workers", "2", "example.png",
            ]),
            mock.patch.object(tagger.memory_policy, "detect_low_memory",
                              return_value=(True, ["RAM 15.02 GiB < 16 GiB"], 15 * 1024 ** 3, None)) as detect,
            mock.patch.object(tagger, "process_images") as process,
            contextlib.redirect_stdout(output),
        ):
            tagger.main()
            detect.assert_not_called()
            args = process.call_args.args[0]
            self.assertFalse(args.low_memory)
            self.assertEqual(args.batch_size, 4)
            self.assertEqual(args.io_workers, 2)
            self.assertIn(
                "[WARN] Clientモードでは低メモリモードは無効です (Clientはモデルを持たないため)。",
                output.getvalue(),
            )
            self.assertNotIn("batch-size=1", output.getvalue())

    def test_low_memory_server_limits_batch_and_workers(self):
        for enabled in (False, True):
            with self.subTest(low_memory=enabled):
                cli = ["--mode", "server"] + (["--low-memory"] if enabled else [])
                args = create_parser().parse_args(cli)
                args.port = 0
                with (
                    mock.patch.dict(tagger.APP_CONFIG, {"server_workers": 4}),
                    mock.patch.object(tagger, "ParallelTagServer") as server_factory,
                    mock.patch.object(tagger.threading, "Thread"),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    tagger.run_server(args)
                    self.assertEqual(server_factory.call_args.args[2], 1 if enabled else 4)
                    handler = server_factory.call_args.args[1]
                    self.assertEqual(handler.batch_limit_override, 1 if enabled else None)

    def test_ncnn_provider_and_precision_reach_runtime(self):
        args = create_parser().parse_args([
            "--provider", "ncnn", "--ncnn-precision", "fp16-arithmetic",
            "--gpu-index", "2",
            "--ncnn-part-size-mib", "128",
        ])
        options = runtime_cli_options(args)
        self.assertEqual(options["provider"], "ncnn")
        self.assertEqual(options["ncnn_precision"], "fp16-arithmetic")
        self.assertEqual(options["gpu_index"], 2)
        self.assertEqual(options["ncnn_part_size_mib"], 128)


if __name__ == "__main__":
    unittest.main()
