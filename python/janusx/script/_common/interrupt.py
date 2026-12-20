#!/usr/bin/env python
# -*- coding: utf-8 -*-
from __future__ import annotations

import logging
import multiprocessing as mp
import os
import signal
import sys
from functools import wraps
from typing import Callable, Optional, ParamSpec

_FORCE_EXITING = False
_HANDLERS_INSTALLED = False
_SIGINT_RECEIVED = False
_P = ParamSpec("_P")


def readonly_cli(main: Callable[_P, int]) -> Callable[_P, int]:
    """Handle cancellation and closed stdout for read-only CLI commands."""
    @wraps(main)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> int:
        try:
            try:
                return main(*args, **kwargs)
            finally:
                # Short output (including argparse help) may still be buffered.
                sys.stdout.flush()
        except BrokenPipeError:
            # Prevent another flush of the broken pipe at interpreter shutdown.
            try:
                with open(os.devnull, "wb") as sink:
                    os.dup2(sink.fileno(), sys.stdout.fileno())
            except (AttributeError, OSError, ValueError):
                pass
            return 0
        except KeyboardInterrupt:
            return 130

    return run


def _terminate_active_children() -> None:
    # Python multiprocessing workers.
    try:
        for child in list(mp.active_children()):
            try:
                child.terminate()
            except Exception:
                pass
        for child in list(mp.active_children()):
            try:
                child.join(timeout=0.25)
            except Exception:
                pass
    except Exception:
        pass

    # Other child processes (subprocess, native workers).
    try:
        from .sysinfo import terminate_descendants

        terminate_descendants(os.getpid(), timeout_s=0.5)
    except Exception:
        pass


def force_exit(
    code: int = 130,
    msg: Optional[str] = None,
    *,
    signum: Optional[int] = None,
) -> None:
    global _FORCE_EXITING
    if _FORCE_EXITING:
        os._exit(int(code))
    _FORCE_EXITING = True
    if msg:
        try:
            print(str(msg), file=sys.stderr, flush=True)
        except Exception:
            pass
        # The stderr message is easy to lose in batch jobs or redirected
        # terminals.  Mirror it into the active JanusX file log before the
        # process is force-exited.  This covers every CLI module because the
        # launcher installs these handlers before dispatching a subcommand.
        try:
            signal_label = ""
            if signum is not None:
                try:
                    signal_label = f" signal={signal.Signals(int(signum)).name}"
                except (ValueError, TypeError):
                    signal_label = f" signal={int(signum)}"
            logging.getLogger().error(
                "JanusX process terminated%s (exit_code=%d): %s",
                signal_label,
                int(code),
                str(msg),
            )
        except Exception:
            pass
    try:
        _terminate_active_children()
    finally:
        try:
            from .log import finalize_logging

            finalize_logging(success=False)
        except Exception:
            pass
        try:
            logging.shutdown()
        finally:
            os._exit(int(code))


def install_interrupt_handlers() -> None:
    global _HANDLERS_INSTALLED
    if _HANDLERS_INSTALLED:
        return

    def _handler(signum, _frame) -> None:
        global _SIGINT_RECEIVED
        sigterm = int(getattr(signal, "SIGTERM", -1))
        sigbreak = int(getattr(signal, "SIGBREAK", -1))
        s = int(signum)
        if s == sigterm:
            force_exit(143, "Terminated.", signum=s)
        elif s == sigbreak:
            force_exit(131, "Interrupted by user (Ctrl+Break).", signum=s)
        else:
            if not _SIGINT_RECEIVED:
                _SIGINT_RECEIVED = True
                raise KeyboardInterrupt
            force_exit(130, "Interrupted by user (Ctrl+C).", signum=s)

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handler)
        except Exception:
            pass

    _HANDLERS_INSTALLED = True

