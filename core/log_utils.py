import sys
import threading
from contextlib import contextmanager

try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except ImportError:
    try:
        from streamlit.scriptrunner import add_script_run_ctx, get_script_run_ctx
    except ImportError:
        add_script_run_ctx = None
        get_script_run_ctx = None

class StreamlitRedirect:
    def __init__(self, placeholder):
        self.placeholder = placeholder
        self.buffer = ""
        self.lock = threading.Lock()
        self.ctx = get_script_run_ctx() if get_script_run_ctx else None
        self.placeholder.code(self.buffer, language="text")

    def write(self, string):
        with self.lock:
            if self.ctx and get_script_run_ctx:
                if not get_script_run_ctx():
                    add_script_run_ctx(ctx=self.ctx)
            
            self.buffer += string
            try:
                self.placeholder.code(self.buffer, language="text")
            except Exception:
                pass
        
    def flush(self):
        pass

@contextmanager
def st_stdout_redirect(placeholder):
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = StreamlitRedirect(placeholder)
    sys.stderr = sys.stdout
    try:
        yield
    finally:
        sys.stdout = old_stdout
        sys.stderr = old_stderr
