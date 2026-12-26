"""Apply Landlock rules to this process, then exec a command in place.

EvoScientist runs this file's text, never the file, as::

    <python> -I -S -c <text> <handled> <report fd> [<rights> <path>]... -- <argv>

Standard library only: ``-S`` skips site-packages and ``-I`` keeps the
command's folder off ``sys.path``. Right before the exec it writes ``ok`` to
the report fd, which the exec then closes. A failure before that writes the
cause instead, and a failed exec writes it after ``ok``; either way it exits
125, so the command never runs without its rules.
"""

import ctypes
import os
import signal
import sys

# The generic system-call table: the same numbers on x86_64 and arm64.
CREATE_RULESET, ADD_RULE, RESTRICT_SELF = 444, 445, 446
RULE_PATH_BENEATH = 1
PR_SET_NO_NEW_PRIVS = 38


class PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


def apply(handled, rules):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def call(what, *args):
        result = libc.syscall(*args)
        if result < 0:
            err = ctypes.get_errno()
            raise OSError(err, f"{what}: {os.strerror(err)}")
        return result

    attr = ctypes.c_uint64(handled)
    ruleset = call(
        "landlock_create_ruleset",
        ctypes.c_long(CREATE_RULESET),
        ctypes.byref(attr),
        ctypes.c_size_t(ctypes.sizeof(attr)),
        ctypes.c_uint32(0),
    )
    for rights, path in rules:
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            continue  # gone since EvoScientist looked: left out for this command
        try:
            rule = PathBeneath(rights, fd)
            call(
                f"cannot grant {path}",
                ctypes.c_long(ADD_RULE),
                ctypes.c_int(ruleset),
                ctypes.c_int(RULE_PATH_BENEATH),
                ctypes.byref(rule),
                ctypes.c_uint32(0),
            )
        finally:
            os.close(fd)
    if libc.prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"no_new_privs: {os.strerror(err)}")
    call(
        "landlock_restrict_self",
        ctypes.c_long(RESTRICT_SELF),
        ctypes.c_int(ruleset),
        ctypes.c_uint32(0),
    )
    os.close(ruleset)


def main(args):
    report = int(args[1])
    os.set_inheritable(report, False)  # closed by the exec: the start signal
    try:
        split = args.index("--", 2)
        pairs = args[2:split]
        rules = [(int(pairs[i]), pairs[i + 1]) for i in range(0, len(pairs), 2)]
        argv = args[split + 1 :]
        apply(int(args[0]), rules)
        # Python ignores both and an exec keeps that: `cmd | head` would end
        # `cmd` with EPIPE errors, or never.
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        signal.signal(signal.SIGXFSZ, signal.SIG_DFL)
        os.write(report, b"ok\n")
        os.execvp(argv[0], argv)
    except BaseException as exc:
        os.write(report, str(exc).encode("utf-8", "replace") or b"failed")
        os._exit(125)


if __name__ == "__main__":
    main(sys.argv[1:])
