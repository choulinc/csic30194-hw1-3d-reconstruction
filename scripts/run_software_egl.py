#!/usr/bin/env python3
"""Run a command exposing only Mesa's software EGL device to Habitat.

Habitat 0.3.3 constructs a context directly, without Magnum application's
MAGNUM_DEVICE argument parsing. On multi-GPU hosts its default device can be
an inaccessible DRM device. This adapter filters enumeration, not permissions.
It never opens a hardware device. Generated native code stays in .tools/.
"""
import os
from pathlib import Path
import subprocess
import sys

SOURCE = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
typedef unsigned int Boolean;
typedef void *Device;
typedef void (*Proc)(void);
typedef Proc (*GetProc)(const char *);
typedef Boolean (*QueryDevices)(int, Device *, int *);
typedef const char *(*QueryString)(Device, int);
static GetProc real_get(void) {
    return (GetProc)dlsym(RTLD_NEXT, "eglGetProcAddress");
}
Boolean eglQueryDevicesEXT(int maximum, Device *devices, int *count) {
    GetProc get = real_get();
    QueryDevices query = (QueryDevices)get("eglQueryDevicesEXT");
    QueryString string = (QueryString)get("eglQueryDeviceStringEXT");
    Device all[128];
    int total = 0;
    if (!query(128, all, &total)) return 0;
    *count = 0;
    for (int i = 0; i < total; ++i) {
        const char *extensions = string(all[i], 0x3055);
        if (extensions && strstr(extensions, "EGL_MESA_device_software")) {
            *count = 1;
            if (maximum > 0 && devices) devices[0] = all[i];
            return 1;
        }
    }
    return 1;
}
Proc eglGetProcAddress(const char *name) {
    if (!strcmp(name, "eglQueryDevicesEXT")) return (Proc)eglQueryDevicesEXT;
    return real_get()(name);
}
'''


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Usage: run_software_egl.py COMMAND [ARGUMENTS...]')
    root = Path(__file__).resolve().parents[1]
    folder = root/'.tools'
    folder.mkdir(exist_ok=True)
    source, library = folder/'software_egl.c', folder/'libsoftware_egl.so'
    if not source.is_file() or source.read_text() != SOURCE or not library.is_file():
        source.write_text(SOURCE)
        subprocess.run(['cc', '-shared', '-fPIC', '-O2', str(source), '-o', str(library), '-ldl'], check=True)
    env = os.environ.copy()
    env.update(HABITAT_GPU_DEVICE_ID='-1', LIBGL_ALWAYS_SOFTWARE='1', EGL_PLATFORM='surfaceless',
               __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/50_mesa.json',
               MAGNUM_DEVICE='0')
    env['LD_PRELOAD'] = str(library) + (':'+env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
    os.execvpe(sys.argv[1], sys.argv[1:], env)


if __name__ == '__main__':
    main()
