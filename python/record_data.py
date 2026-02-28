import pyrealsense2 as rs
import numpy as np
import cv2
import os

# Create output directories
color_dir = "color_images"
depth_dir = "depth_images"
os.makedirs(color_dir, exist_ok=True)
os.makedirs(depth_dir, exist_ok=True)

# Initialize the RealSense pipeline
pipeline = rs.pipeline()
config = rs.config()

# Configure the pipeline to enable both color and depth streams
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)  # Color stream
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)   # Depth stream

# Start the pipeline
pipeline.start(config)

align = rs.align(rs.stream.color)

try:
    frame_count = 0  # Counter to save frames with unique names

    while True:
        # Wait for a coherent pair of frames: color and depth
        frames = pipeline.wait_for_frames()
        aligned_frames = align.process(frames)
        
        color_frame = aligned_frames.get_color_frame()
        depth_frame = aligned_frames.get_depth_frame()

        if not color_frame or not depth_frame:
            continue

        # Convert frames to numpy arrays
        color_image = np.asanyarray(color_frame.get_data())
        depth_image = np.asanyarray(depth_frame.get_data())

        # Display the color and depth images
        depth_colored = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)  # Optional visualization
        cv2.imshow("Color Image", color_image)
        cv2.imshow("Depth Image (Visualization)", depth_colored)

        # Save the raw depth image (uint16)
        color_filename = os.path.join(color_dir, f"color_frame_{frame_count:04d}.png")
        depth_filename = os.path.join(depth_dir, f"depth_frame_{frame_count:04d}.png")

        cv2.imwrite(color_filename, color_image)  # Save color image
        cv2.imwrite(depth_filename, depth_image)  # Save raw depth image

        print(f"Saved: {color_filename}, {depth_filename}")

        frame_count += 1

        # Break on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Stop the pipeline and close windows
    pipeline.stop()
    cv2.destroyAllWindows()

