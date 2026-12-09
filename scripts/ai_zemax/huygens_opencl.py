"""Optional float64 Gaussian spreading via the installed OpenCL GPU driver."""
import ctypes as c
from ctypes.util import find_library
from functools import lru_cache
import os

import numpy as np


class GPUUnavailable(RuntimeError):
    pass


_SOURCE = b"""
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL EXTENSION cl_khr_int64_base_atomics : enable
void add64(volatile __global ulong *addr, double val) {
    ulong old = atom_cmpxchg(addr, (ulong)0, (ulong)0);
    for (;;) {
        ulong prev = atom_cmpxchg(addr, old, as_ulong(as_double(old)+val));
        if (prev == old) return;
        old = prev;
    }
}
__kernel void spread(__global const double2 *xy, __global const double2 *coef,
                     __global ulong *grid, int side, int halfwidth, double beta) {
    size_t j = get_global_id(0);
    double2 p=xy[j], v=coef[j];
    int ix=(int)floor(p.x+.5), iy=(int)floor(p.y+.5);
    double wx[21];
    for(int t=-halfwidth;t<=halfwidth;t++){
        double d=ix+t-p.x;
        wx[t+halfwidth]=exp(-beta*d*d);
    }
    for(int t=-halfwidth;t<=halfwidth;t++){
        double d=iy+t-p.y;
        double2 row=v*exp(-beta*d*d);
        int base=((iy+t+side)%side)*side;
        for(int s=-halfwidth;s<=halfwidth;s++){
            int idx=2*(base+(ix+s+side)%side);
            add64(grid+idx,row.x*wx[s+halfwidth]);
            add64(grid+idx+1,row.y*wx[s+halfwidth]);
        }
    }
}
"""


def _ok(status, operation):
    if status:
        raise GPUUnavailable(f'OpenCL {operation} failed ({status}).')


P, U, I, Z, B = c.c_void_p, c.c_uint, c.c_int, c.c_size_t, c.c_ulonglong
PI, PU, PP, PZ = c.POINTER(I), c.POINTER(U), c.POINTER(P), c.POINTER(Z)


@lru_cache(maxsize=1)
def _runtime():
    try:
        lib = (c.WinDLL('OpenCL.dll', winmode=0x800) if os.name == 'nt'
               else c.CDLL(find_library('OpenCL') or 'libOpenCL.so.1'))
    except OSError as exc:
        raise GPUUnavailable('No OpenCL driver was found.') from exc
    def bind(name, result, *args):
        fn = getattr(lib, 'cl'+name)
        fn.restype, fn.argtypes = result, args
    bind('GetPlatformIDs', I, U, PP, PU)
    bind('GetDeviceIDs', I, P, B, U, PP, PU)
    bind('GetDeviceInfo', I, P, U, Z, P, PZ)
    bind('CreateContext', P, P, U, PP, P, P, PI)
    bind('CreateProgramWithSource', P, P, U, c.POINTER(c.c_char_p), PZ, PI)
    bind('BuildProgram', I, P, U, PP, c.c_char_p, P, P)
    bind('CreateCommandQueue', P, P, P, B, PI)
    bind('CreateKernel', P, P, c.c_char_p, PI)
    bind('CreateBuffer', P, P, B, Z, P, PI)
    bind('SetKernelArg', I, P, U, Z, P)
    bind('EnqueueNDRangeKernel', I, P, P, U, PZ, PZ, PZ, U, P, P)
    bind('EnqueueReadBuffer', I, P, P, U, Z, Z, P, U, P, P)
    bind('Finish', I, P)
    for kind in ('Context', 'Program', 'MemObject', 'Kernel', 'CommandQueue'):
        bind('Release'+kind, I, P)
    count = U()
    _ok(lib.clGetPlatformIDs(0, None, c.byref(count)), 'platform discovery')
    platforms = (P*count.value)()
    _ok(lib.clGetPlatformIDs(count, platforms, None), 'platform list')
    for platform in platforms:
        if lib.clGetDeviceIDs(platform, 4, 0, None, c.byref(count)) or not count.value:
            continue
        devices = (P*count.value)()
        _ok(lib.clGetDeviceIDs(platform, 4, count, devices, None), 'device list')
        for handle in devices:
            device, status = P(handle), I()
            def info(key):
                length = Z()
                _ok(lib.clGetDeviceInfo(device, key, 0, None, c.byref(length)), 'device info')
                buf = c.create_string_buffer(length.value)
                _ok(lib.clGetDeviceInfo(device, key, length, buf, None), 'device info')
                return buf.value.decode(errors='replace')
            ext = info(0x1030).split()
            if not {'cl_khr_fp64', 'cl_khr_int64_base_atomics'}.issubset(ext):
                continue
            name = info(0x102B)
            ctx = lib.clCreateContext(None, 1, c.byref(device), None, None, c.byref(status))
            if status.value:
                continue
            source = c.c_char_p(_SOURCE)
            program = lib.clCreateProgramWithSource(ctx, 1, c.byref(source), None, c.byref(status))
            if not status.value and not lib.clBuildProgram(program, 1, c.byref(device), None, None, None):
                return lib, ctx, program, device, name
            if program:
                lib.clReleaseProgram(program)
            lib.clReleaseContext(ctx)
    raise GPUUnavailable('No suitable OpenCL GPU with double precision and 64-bit atomics.')


def gpu_grid(xy, coef, side, halfwidth, beta, check):
    if halfwidth > 10:
        raise ValueError('Unsupported OpenCL gridding stencil.')
    lib, ctx, program, device, name = _runtime()
    status = I()
    resources = []
    def own(handle, kind):
        _ok(status.value, kind)
        resources.append((getattr(lib, 'clRelease'+kind), handle))
        return handle
    try:
        q = own(lib.clCreateCommandQueue(ctx, device, 0, c.byref(status)), 'CommandQueue')
        kernel = own(lib.clCreateKernel(program, b'spread', c.byref(status)), 'Kernel')
        grid = np.zeros((side, side), dtype=np.complex128)
        args = []
        for arr, flags in ((xy, 4), (coef, 4), (grid, 1)):
            buf = own(lib.clCreateBuffer(ctx, flags|32, arr.nbytes, arr.ctypes.data, c.byref(status)), 'MemObject')
            args.append(P(buf))
        for i, arg in enumerate([*args, I(side), I(halfwidth), c.c_double(beta)]):
            _ok(lib.clSetKernelArg(kernel, i, c.sizeof(arg), c.byref(arg)), 'argument')
        for offset in range(0, len(xy), 32768):
            check()
            n = Z(min(32768, len(xy)-offset))
            _ok(lib.clEnqueueNDRangeKernel(q, kernel, 1, c.byref(Z(offset)), c.byref(n), None, 0, None, None), 'spread')
            _ok(lib.clFinish(q), 'completion')
        _ok(lib.clEnqueueReadBuffer(q, args[2], 1, 0, grid.nbytes, grid.ctypes.data, 0, None, None), 'read')
        return grid, 'OpenCL GPU · '+name
    finally:
        for release, handle in reversed(resources):
            release(handle)
