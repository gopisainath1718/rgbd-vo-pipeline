#include <librealsense2/rs.hpp> // RealSense SDK
#include <fcntl.h>              // For shared memory
#include <sys/mman.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>   // OpenCV for image processing
#include <iostream>
#include <filesystem>           // For creating directories

#define SHARED_MEMORY_NAME "/shared_memory_vo"
#define IMAGE_WIDTH 640
#define IMAGE_HEIGHT 480
#define COLOR_CHANNELS 3
#define DEPTH_BYTES_PER_PIXEL 2
#define SHARED_MEMORY_SIZE (IMAGE_WIDTH * IMAGE_HEIGHT * COLOR_CHANNELS + IMAGE_WIDTH * IMAGE_HEIGHT * DEPTH_BYTES_PER_PIXEL)

namespace fs = std::filesystem;

void capture_and_save_images(rs2::pipeline &pipe, const std::string &color_folder, const std::string &depth_folder) {
    rs2::align align_to_color(RS2_STREAM_COLOR);
    int frame_count = 0;

    while (true) {
        rs2::frameset frames = pipe.wait_for_frames();
        rs2::frameset aligned_frames = align_to_color.process(frames);
        rs2::frame color_frame = aligned_frames.get_color_frame();
        rs2::frame depth_frame = aligned_frames.get_depth_frame();

        if (!color_frame || !depth_frame) {
            std::cerr << "No aligned frames captured.\n";
            continue;
        }

        cv::Mat color_mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_8UC3, (void*)color_frame.get_data());
        cv::Mat depth_mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_16UC1, (void*)depth_frame.get_data());

        std::string color_filename = color_folder + "/color_frame_" + cv::format("%04d", frame_count) + ".png";
        std::string depth_filename = depth_folder + "/depth_frame_" + cv::format("%04d", frame_count) + ".png";

        cv::imwrite(color_filename, color_mat);

        cv::Mat depth_visual;
        depth_mat.convertTo(depth_visual, CV_8U, 255.0 / 1000.0);
        cv::imwrite(depth_filename, depth_visual);

        cv::imshow("Aligned Color Image", color_mat);
        cv::imshow("Aligned Depth Image", depth_visual);

        if (cv::waitKey(1) == 'q') break;

        frame_count++;
    }
}

void capture_and_share_memory(rs2::pipeline &pipe, void* shared_mem) {
    rs2::align align_to_color(RS2_STREAM_COLOR);

    while (true) {
        rs2::frameset frames = pipe.wait_for_frames();
        rs2::frameset aligned_frames = align_to_color.process(frames);
        rs2::frame color_frame = aligned_frames.get_color_frame();
        rs2::frame depth_frame = aligned_frames.get_depth_frame();

        if (!color_frame || !depth_frame) {
            std::cerr << "No aligned frames captured.\n";
            continue;
        }

        cv::Mat color_mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_8UC3, (void*)color_frame.get_data());
        cv::Mat depth_mat(cv::Size(IMAGE_WIDTH, IMAGE_HEIGHT), CV_16UC1, (void*)depth_frame.get_data());

        memcpy((char*)shared_mem, color_mat.data, color_mat.total() * color_mat.elemSize());
        memcpy((char*)shared_mem + color_mat.total() * color_mat.elemSize(), depth_mat.data, depth_mat.total() * depth_mat.elemSize());

        cv::imshow("Aligned Color Image", color_mat);
        cv::Mat depth_visual;
        depth_mat.convertTo(depth_visual, CV_8U, 255.0 / 1000.0);
        cv::imshow("Aligned Depth Image", depth_visual);

        if (cv::waitKey(1) == 'q') break;
    }
}

void read_and_share_from_files(void* shared_mem, const std::string &color_folder, const std::string &depth_folder) {
    int frame_count = 0;

    while (true) {
        std::string color_filename = color_folder + "/color_frame_" + cv::format("%04d", frame_count) + ".png";
        std::string depth_filename = depth_folder + "/depth_frame_" + cv::format("%04d", frame_count) + ".png";

        if (!fs::exists(color_filename) || !fs::exists(depth_filename)) {
            std::cerr << "No more files to read. Restarting from beginning.\n";
            frame_count = 0;
            continue;
        }

        cv::Mat color_mat = cv::imread(color_filename);
        cv::Mat depth_visual = cv::imread(depth_filename, cv::IMREAD_GRAYSCALE);

        if (color_mat.empty() || depth_visual.empty()) {
            std::cerr << "Error reading images from file.\n";
            frame_count++;
            continue;
        }

        memcpy((char*)shared_mem, color_mat.data, color_mat.total() * color_mat.elemSize());
        memcpy((char*)shared_mem + color_mat.total() * color_mat.elemSize(), depth_visual.data, depth_visual.total() * depth_visual.elemSize());

        cv::imshow("Aligned Color Image", color_mat);
        cv::imshow("Aligned Depth Image", depth_visual);

        if (cv::waitKey(1) == 'q') break;

        frame_count++;
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: ./program <mode>\nModes:\n  1 - Capture and save images to file\n  2 - Capture and share via shared memory\n  3 - Read from file and share via shared memory\n";
        return 1;
    }

    int mode = std::stoi(argv[1]);

    std::string data_folder = "data";
    std::string color_folder = data_folder + "/color_images";
    std::string depth_folder = data_folder + "/depth_images";

    rs2::pipeline pipe;
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, IMAGE_WIDTH, IMAGE_HEIGHT, RS2_FORMAT_BGR8, 30);
    cfg.enable_stream(RS2_STREAM_DEPTH, IMAGE_WIDTH, IMAGE_HEIGHT, RS2_FORMAT_Z16, 30);

    if (mode == 1) {
        fs::create_directories(color_folder);
        fs::create_directories(depth_folder);

        pipe.start(cfg);
        capture_and_save_images(pipe, color_folder, depth_folder);
        pipe.stop();
    } else if (mode == 2) {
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

        pipe.start(cfg);
        capture_and_share_memory(pipe, shared_mem);
        pipe.stop();

        munmap(shared_mem, SHARED_MEMORY_SIZE);
        shm_unlink(SHARED_MEMORY_NAME);
    } else if (mode == 3) {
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

        read_and_share_from_files(shared_mem, color_folder, depth_folder);

        munmap(shared_mem, SHARED_MEMORY_SIZE);
        shm_unlink(SHARED_MEMORY_NAME);
    } else {
        std::cerr << "Invalid mode selected.\n";
        return 1;
    }

    return 0;
}
