import contextlib

settings = {"PT_COMPILE_ONLY_MODE": False}


@contextlib.contextmanager
def env_setting(name, value):
    previous = settings[name]
    settings[name] = value
    try:
        yield
    finally:
        settings[name] = previous
