#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <opencv2/opencv.hpp>
#include <iostream>

#define SHARED_MEMORY_NAME "/shared_memory_vo"
#define IMAGE_SIZE (640 * 480 * 3 + 640 * 480 * 2)

int main() {
    // Open shared memory
    int fd = shm_open(SHARED_MEMORY_NAME, O_RDONLY, 0666);
    if (fd == -1) { perror("shm_open"); return 1; }
    void* shared_mem = mmap(0, IMAGE_SIZE, PROT_READ, MAP_SHARED, fd, 0);
    if (shared_mem == MAP_FAILED) { perror("mmap"); return 1; }

    while (true) {
        // Reconstruct images
        cv::Mat color(480, 640, CV_8UC3, (void*)shared_mem);
        cv::Mat depth(480, 640, CV_16U, (void*)((char*)shared_mem + color.total() * color.elemSize()));

        // Display images
        cv::imshow("Shared Color", color);
        cv::imshow("Shared Depth", depth);
        if (cv::waitKey(30) == 'q') break;
    }

    munmap(shared_mem, IMAGE_SIZE);
    close(fd);
    return 0;
}
