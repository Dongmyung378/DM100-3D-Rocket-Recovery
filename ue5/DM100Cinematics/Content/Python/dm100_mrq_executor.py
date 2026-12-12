"""Headless UE 5.4 Movie Render Queue runtime executor for DM100 3D 1080p offline renders.

Registered on engine startup via `Content/Python/init_unreal.py` and invoked with
`-game`, `-MoviePipelineLocalExecutorClass`, and `-ExecutorPythonClass`:
  UnrealEditor-Cmd.exe DM100Cinematics.uproject /Game/DM100/Maps/DM100_RTLS_Level -game ^
      -LevelSequence=/Game/DM100/Sequences/LS_DM100_Calm_3D ^
      -OutDir=ue5/renders/calm -StartFrame=0 -EndFrame=300 -ResX=1920 -ResY=1080 -FPS=30
"""

from __future__ import annotations

import json
from pathlib import Path

import unreal  # type: ignore[import-not-found]

# Module-level queue survives UE 5.4 Python UObject wrapper recreation across delegate callbacks
_PENDING_JOBS: list[object] = []


@unreal.uclass()
class DM100RuntimeMRQExecutor(unreal.MoviePipelinePythonHostExecutor):
    active_pipeline = unreal.uproperty(unreal.MoviePipeline)

    def _post_init(self) -> None:
        self.active_pipeline = None

    def _build_job(
        self,
        *,
        seq_path: str,
        out_dir: str,
        prefix: str,
        start_f: int,
        end_f: int,
        res_x: int,
        res_y: int,
        fps: int,
        samples: int,
        engine_warmup: int,
        render_warmup: int,
        tile_count: int = 1,
    ) -> object:
        job = self.pipeline_queue.allocate_new_job(unreal.MoviePipelineExecutorJob)
        job.job_name = f"DM100_{prefix}_{start_f}_{end_f}"
        job.sequence = unreal.SoftObjectPath(seq_path)

        cfg = job.get_configuration()
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineDeferredPassBase)
        cfg.find_or_add_setting_by_class(unreal.MoviePipelineImageSequenceOutput_PNG)

        out_set = cfg.find_or_add_setting_by_class(unreal.MoviePipelineOutputSetting)
        out_set.output_directory = unreal.DirectoryPath(out_dir)
        out_set.file_name_format = f"{prefix}_{{frame_number}}"
        out_set.output_resolution = unreal.IntPoint(res_x, res_y)
        out_set.use_custom_frame_rate = True
        out_set.output_frame_rate = unreal.FrameRate(fps, 1)
        out_set.use_custom_playback_range = True
        out_set.custom_start_frame = start_f
        out_set.custom_end_frame = end_f
        out_set.zero_pad_frame_numbers = 6

        aa_set = cfg.find_or_add_setting_by_class(unreal.MoviePipelineAntiAliasingSetting)
        aa_set.spatial_sample_count = samples
        aa_set.temporal_sample_count = 1
        aa_set.override_anti_aliasing = True
        aa_set.anti_aliasing_method = unreal.AntiAliasingMethod.AAM_NONE
        aa_set.engine_warm_up_count = engine_warmup
        aa_set.render_warm_up_count = render_warmup

        if tile_count > 1 and hasattr(unreal, "MoviePipelineHighResSetting"):
            hr_set = cfg.find_or_add_setting_by_class(unreal.MoviePipelineHighResSetting)
            hr_set.tile_count = int(tile_count)
            hr_set.overlap_ratio = 0.10
            hr_set.override_sub_surface_scattering = True

        cvar_set = cfg.find_or_add_setting_by_class(unreal.MoviePipelineConsoleVariableSetting)
        pool_mb = 1536.0 if (res_x >= 3840 or tile_count > 1) else 1024.0
        for k_cvar, v_cvar in (
            ("r.Streaming.PoolSize", pool_mb),
            ("r.TranslucencyLightingVolumeDim", 32.0),
            ("r.MotionBlurQuality", 0.0),
            ("r.ToneMapper.Sharpen", 0.5),
            ("r.Shadow.CSM.MaxCascades", 4.0),
            ("r.SkyAtmosphere.FastSkyLUT", 1.0),
        ):
            cvar_set.add_or_update_console_variable(k_cvar, v_cvar)

        cfg.initialize_transient_settings()
        return job

    def _start_next_job(self) -> None:
        if not _PENDING_JOBS:
            self.active_pipeline = None
            self.on_executor_finished_impl()
            return
        job = _PENDING_JOBS.pop(0)
        unreal.log(f"[DM100-MRQ] Launching queued job: {job.job_name}")
        self.active_pipeline = unreal.new_object(
            self.target_pipeline_class,
            outer=self.get_last_loaded_world(),
            base_type=unreal.MoviePipeline,
        )
        self.active_pipeline.on_movie_pipeline_finished_delegate.add_function_unique(
            self, "on_movie_pipeline_finished"
        )
        self.active_pipeline.initialize(job)

    @unreal.ufunction(override=True)
    def execute_delayed(self, in_pipeline_queue) -> None:
        _tokens, _switches, params = unreal.SystemLibrary.parse_command_line(
            unreal.SystemLibrary.get_command_line()
        )
        seq_path = params.get("LevelSequence", "/Game/DM100/Sequences/LS_DM100_Calm_3D")
        out_dir = params.get("OutDir", "d:/Projects/DM100-3D-Rocket-Recovery/ue5/renders/dm100")
        res_x = int(params.get("ResX", "1920"))
        res_y = int(params.get("ResY", "1080"))
        fps = int(params.get("FPS", "30"))
        # Custom playback range in UE 5.4 MRQ uses the LevelSequence display rate (50 fps)
        seq_fps = int(params.get("SeqFPS", "50"))
        samples = int(params.get("Samples", "4"))
        engine_warmup = int(params.get("EngineWarmUp", "60"))
        render_warmup = int(params.get("RenderWarmUp", "4"))
        tile_count = int(params.get("TileCount", "2" if res_x >= 3840 else "1"))
        windows_json = params.get("WindowsJson", "")

        self.pipeline_queue = unreal.new_object(unreal.MoviePipelineQueue, outer=self)
        _PENDING_JOBS.clear()

        if windows_json and Path(windows_json).exists():
            win_specs = json.loads(Path(windows_json).read_text(encoding="utf-8"))
            unreal.log(
                f"[DM100-MRQ] Batch rendering {len(win_specs)} windows from {windows_json} "
                f"({res_x}x{res_y}@{fps}fps, seq_fps={seq_fps}, samples={samples}, "
                f"warmup={engine_warmup}/{render_warmup})"
            )
            for w in win_specs:
                w_prefix = str(w["name"])
                w_start = int(round(float(w["start_s"]) * seq_fps))
                w_end = int(round(float(w["end_s"]) * seq_fps))
                if w_end <= w_start:
                    continue
                _PENDING_JOBS.append(
                    self._build_job(
                        seq_path=seq_path,
                        out_dir=out_dir,
                        prefix=w_prefix,
                        start_f=w_start,
                        end_f=w_end,
                        res_x=res_x,
                        res_y=res_y,
                        fps=fps,
                        samples=samples,
                        engine_warmup=engine_warmup,
                        render_warmup=render_warmup,
                        tile_count=tile_count,
                    )
                )
        else:
            start_f = int(params.get("StartFrame", "0"))
            end_f = int(params.get("EndFrame", "150"))
            prefix = params.get("Prefix", "dm100")
            unreal.log(
                f"[DM100-MRQ] Starting offline render: seq={seq_path}, frames={start_f}..{end_f}, "
                f"{res_x}x{res_y}@{fps}fps, samples={samples}, "
                f"warmup={engine_warmup}/{render_warmup} -> {out_dir}"
            )
            _PENDING_JOBS.append(
                self._build_job(
                    seq_path=seq_path,
                    out_dir=out_dir,
                    prefix=prefix,
                    start_f=start_f,
                    end_f=end_f,
                    res_x=res_x,
                    res_y=res_y,
                    fps=fps,
                    samples=samples,
                    engine_warmup=engine_warmup,
                    render_warmup=render_warmup,
                )
            )

        self._start_next_job()

    @unreal.ufunction(override=True)
    def on_begin_frame(self) -> None:
        super().on_begin_frame()
        if self.active_pipeline is None and _PENDING_JOBS:
            self._start_next_job()

    @unreal.ufunction(override=True)
    def on_map_load(self, in_world) -> None:
        pass

    @unreal.ufunction(override=True)
    def is_rendering(self) -> bool:
        return self.active_pipeline is not None or bool(_PENDING_JOBS)

    @unreal.ufunction(ret=None, params=[unreal.MoviePipeline, bool])
    def on_movie_pipeline_finished(self, in_pipeline, b_fatal_error: bool) -> None:
        unreal.log(
            f"[DM100-MRQ] Finished offline render job fatal_error={b_fatal_error} "
            f"(remaining={len(_PENDING_JOBS)})"
        )
        self.active_pipeline = None
        if b_fatal_error or not _PENDING_JOBS:
            _PENDING_JOBS.clear()
            self.on_executor_finished_impl()
