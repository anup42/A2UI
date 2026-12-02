// Keep the llama.cpp worker tied to the application that owns its model file.
#include <signal.h>
#include <stdlib.h>
#include <sys/prctl.h>
#include <unistd.h>

extern int llama_server(int, char **) __asm__("_Z12llama_serveriPPc");

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    pid_t owner = (pid_t)strtol(argv[1], NULL, 10);
    if (owner <= 1 || prctl(PR_SET_PDEATHSIG, SIGKILL) != 0 || getppid() != owner)
        return 2;
    argv[1] = argv[0];
    return llama_server(argc - 1, argv + 1);
}
