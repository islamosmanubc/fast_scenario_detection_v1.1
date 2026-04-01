# YOLO26 Object Detection Review Overlay

## Flow
1. Worker decodes the uploaded video with OpenCV and reads the input-video FPS.
2. Sampling stride is computed as `round(input_fps / 2.0)` with a minimum of `1`.
3. Sampled frames are resized to `640x480`.
4. The full sampled-frame list is passed as one batch to Ultralytics `YOLO26n` on `cuda:0` with FP16 enabled.
5. Detections above the configured confidence threshold (`0.3`) are stored in `object_detections`.
6. Worker records detector metadata on the `videos.metadata_json` payload.
7. Worker records split runtime timings for frame sampling, model load, batched inference, and postprocess so upload-page timing output does not conflate inference with decode/setup work.
8. Review page fetches `GET /api/videos/{video_id}/object-detections` and renders the nearest sampled-frame boxes over the video player.
9. Review overlays display estimated distance in meters, not detector confidence, and also draw the steering-adjusted ego-lane ROI.

## Stored metadata
- `source_video_fps`
- `source_video_frame_count`
- `object_detection_model`
- `object_detection_sample_interval_frames`
- `object_detection_sampled_fps`
- `object_detection_input_width`
- `object_detection_input_height`
- `object_detection_confidence_threshold`
- `object_detection_inference_dtype`
- `object_detection_frame_count`
- `object_detection_count`
- `object_detection_runtime_sec`

## Current limitations
- The implementation intentionally sends all sampled frames in one batch to honor the current performance requirement. Very long videos can exceed available GPU memory and will fail fast instead of silently chunking.
- The first worker process run can still spend extra time loading the YOLO26 model. That cost is now reported separately from the batched inference time and is cached for later jobs in the same worker process.
