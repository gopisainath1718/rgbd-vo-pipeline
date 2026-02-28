#include <librealsense2/rs.hpp> // RealSense SDK
#include <fcntl.h>              // For shared memory
#include <sys/mman.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>   // OpenCV for image processing
#include <iostream>

#define SHARED_MEMORY_NAME "/shared_memory_vo"
#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 480
#define COLOR_CHANNELS 3
#define DEPTH_BYTES_PER_PIXEL 2
#define SHARED_MEMORY_SIZE (IMAGE_WIDTH * IMAGE_HEIGHT * COLOR_CHANNELS + IMAGE_WIDTH * IMAGE_HEIGHT * DEPTH_BYTES_PER_PIXEL)

int main() {
    // ---------------- Shared Memory Setup ----------------
    int fd = shm_open(SHARED_MEMORY_NAME, O_CREAT | O_RDWR, 0666);
    if (fd == -1) {
        perror("shm_open");
        return 1;
    }
    ftruncate(fd, SHARED_MEMORY_SIZE);
    void* shared_mem = mmap(0, SHARED_MEMORY_SIZE, PROT_WRITE, MAP_SHARED, fd, 0);
    if (shared_mem == MAP_FAILED) {
        perror("mmap");
        return 1;
    }
    std::cout << "Shared memory allocated: " << SHARED_MEMORY_SIZE << " bytes\n";

    // ---------------- RealSense Initialization ----------------
    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, IMAGE_WIDTH, IMAGE_HEIGHT, RS2_FORMAT_BGR8, 30);
    cfg.enable_stream(RS2_STREAM_DEPTH, IMAGE_WIDTH, IMAGE_HEIGHT, RS2_FORMAT_Z16, 30);

    rs2::align align_to_color(RS2_STREAM_COLOR); // Align depth to color frame

    pipe.start(cfg);

    std::cout << "Starting RealSense Capture with Frame Alignment...\n";

    while (true) {
        // Wait for a pair of frames: color and depth
        rs2::frameset frames = pipe.wait_for_frames();

        // Align frames
        rs2::frameset aligned_frames = align_to_color.process(frames);
        rs2::frame color_frame = aligned_frames.get_color_frame();
        rs2::frame depth_frame = aligned_frames.get_depth_frame();

        if (!color_frame || !depth_frame) {
            std::cerr << "No aligned frames captured.\n";
            continue;
        }

        // Convert to OpenCV Mat
        cv::Mat color_mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_8UC3, (void*)color_frame.get_data());
        cv::Mat depth_mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_16UC1, (void*)depth_frame.get_data());

        // Copy to shared memory
        memcpy((char*)shared_mem, color_mat.data, color_mat.total() * color_mat.elemSize()); // Color image
        memcpy((char*)shared_mem + color_mat.total() * color_mat.elemSize(), depth_mat.data, depth_mat.total() * depth_mat.elemSize()); // Depth image

        // Display for verification
        cv::imshow("Aligned Color Image", color_mat);
        cv::Mat depth_display;
        depth_mat.convertTo(depth_display, CV_8U, 255.0 / 1000.0); // Normalize for display
        cv::imshow("Aligned Depth Image", depth_display);

        if (cv::waitKey(1) == 'q') break; // Exit on 'q'
    }

    // ---------------- Cleanup ----------------
    pipe.stop();
    munmap(shared_mem, SHARED_MEMORY_SIZE);
    shm_unlink(SHARED_MEMORY_NAME);
    std::cout << "Shared memory released. Exiting...\n";
    return 0;
}
