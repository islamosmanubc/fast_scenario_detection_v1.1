# Moderate Object Event Heuristics

## Goal
Derive Milestone 2 moderate safety events from the existing YOLO26 sampled detections plus SEI telemetry, without adding any extra deep learning model.

## Inputs
- YOLO26 detections sampled at `2 FPS`
- Resized inference frames at `640x480`
- SEI telemetry aligned to source-video frame indices

## Core heuristics
1. Approximate object distance from the bounding-box bottom `y` coordinate.
2. Build a steering-adjusted ego-lane ROI as a trapezoid projected from the image bottom toward the horizon.
3. Treat detections whose bottom-center point falls inside that ROI as in-lane candidates.
4. Expand the ROI laterally for VRU risk checks.
5. Estimate closing risk from frame-to-frame distance reduction using simple geometric association, not a tracker model.

## Distance estimate
- The detector does not produce metric depth.
- Distance is approximated from `bbox.y2 / frame_height`.
- A box whose bottom edge is closer to the image bottom is treated as closer to the ego vehicle.
- Evidence payloads explicitly record `distance_estimation_basis: bbox_bottom_y`.

## Ego-lane ROI
- The ROI is a trapezoid.
- The bottom center remains anchored to the image center.
- The top center shifts left or right based on SEI `steering_wheel_angle`.
- This makes the lane ROI follow ego steering direction without a lane-segmentation model.

## Event mapping
- `following_distance`: in-lane lead vehicle with low estimated headway.
- `tailgating`: more severe version of following distance.
- `fcw_warning`: lead vehicle within `20 m` with short TTC or short headway.
- `collision_warning`: very close in-lane `car` while ego speed is above `20 km/h`.
- `near_collision`: very close in-lane object.
- `near_pedestrian_collision`: very close pedestrian near the ego path.
- `object_in_lane`: in-lane obstacle that is not `person`, `car`, or `truck`.
- `vru_at_risk`: close `person`, `bicycle`, or `motorcycle` near the ego path.

## Review visualization
- The review page draws the steering-adjusted ego-lane ROI directly over the video.
- Detection labels show estimated distance in meters.
- The nearest close in-lane lead vehicle is highlighted separately from the other detections.

## Evidence fields
Events persist:
- estimated distance minima
- TTC minima when association is available
- headway minima for lead-vehicle events
- target classes
- ROI strategy
- steering-driven ROI shift

## Limitations
- This is heuristic geometry, not calibrated monocular depth.
- Association is short-horizon and based on box geometry only.
- Very crowded scenes can still swap the implicit lead target between frames.
- A dedicated tracker or lane model can refine these events later, but is not required for the current Milestone 2 path.
