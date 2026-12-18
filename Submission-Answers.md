### 1. How would you scale this from one live camera to 500 cameras streaming at once? Where would it break first?

I would use a distributed architecture where camera streams are divided across multiple processing workers instead of running
everything in one application. Each worker would handle a group of cameras using efficient frame sampling, GPU-based YOLO inference,
and message queues for communication. The first bottleneck would likely be GPU inference capacity and video decoding, followed by 
network bandwidth and memory usage. I would monitor latency and FPS and scale workers horizontally as the number of cameras increases.

### 2. How would you avoid double-counting or losing track of a person if they briefly leave the camera's view?

I would use a tracking algorithm such as ByteTrack to maintain consistent IDs across consecutive frames and retain 
temporary track states for a configurable period when a person disappears. I would also use entry/exit line-crossing logic,
cooldowns, and duplicate-event prevention to avoid counting the same movement multiple times. For longer disappearances or 
camera blind spots, a Re-Identification model could help reconnect identities, although tracking accuracy may still be affected
by occlusion and similar appearances.

### 3. How would you handle a camera feed that's consistently blurry or poor quality — flag it, skip it, or something else?

I would continuously evaluate frame quality using metrics such as Laplacian variance to detect blur and maintain a
camera-level quality status. I would flag consistently poor-quality feeds and generate an alert rather than silently
treating unreliable detections as accurate results. Extremely blurry frames could be skipped for person detection while
basic stream monitoring continues. I would also track the duration and frequency of poor-quality frames so the camera 
can be inspected or adjusted.
