"""
Process-safe glossary generation worker
========================================
This module provides a pickleable function for glossary generation
that can be run in a separate process using ProcessPoolExecutor.
"""

import os
import sys
import json
import time

import mobile_runtime

def generate_glossary_in_process(output_dir, chapters_data, instructions, env_vars, log_queue=None, log_file_path=None,
                                 capture_stdio=True, isolate_env=False):
    """
    Generate glossary in a separate process to avoid GIL blocking.
    
    Args:
        output_dir: Output directory path
        chapters_data: Serialized chapters data
        instructions: Glossary instructions
        env_vars: Environment variables to set
        log_queue: Queue to send logs back to main process (optional)
        log_file_path: File path to append logs for the parent process to tail (optional)
        capture_stdio: Redirect stdout/stderr and logging into the log capture
            (default; the worker owns its process). Pass False when running in a
            thread of the caller's process (Glossarion Mobile has no worker
            processes): the process-wide streams and logging handlers are then
            left alone, and GlossaryManager gets no log callback, because its
            set_output_redirect() would replace the process-wide sys.stdout.
        isolate_env: Restore, when this call returns, every os.environ key that
            env_vars changed. Default False keeps env_vars applied, as in a
            worker process. In-thread callers pass True.
    
    Returns:
        Dictionary with glossary results or error info
    """
    import io
    import sys
    from io import StringIO
    
    # Capture ALL output - both stdout and stderr
    captured_logs = []
    
    class LogCapture:
        def __init__(self, queue=None, log_file_path=None):
            self.queue = queue
            self.log_file_path = log_file_path
            self.buffer = ""
            
        def _append_file(self, line: str) -> None:
            if not self.log_file_path:
                return
            try:
                # Best-effort append; keep it simple and resilient
                with open(self.log_file_path, "a", encoding="utf-8", errors="ignore") as f:
                    f.write(str(line) + "\n")
            except Exception:
                pass
            
        def write(self, text):
            if text:
                # Buffer text and send complete lines
                self.buffer += text
                while '\n' in self.buffer:
                    line, self.buffer = self.buffer.split('\n', 1)
                    if line:
                        captured_logs.append(line)
                        # Mirror to file for parent-side tailing
                        self._append_file(line)
                        if self.queue:
                            try:
                                self.queue.put(line)
                            except:
                                pass
        
        def flush(self):
            if self.buffer:
                captured_logs.append(self.buffer)
                self._append_file(self.buffer)
                if self.queue:
                    try:
                        self.queue.put(self.buffer)
                    except:
                        pass
                self.buffer = ""
    
    # isolate_env: previous value (None = unset) of every env key this call changed
    saved_env = {}
    try:
        # Redirect BOTH stdout and stderr to capture ALL output
        log_capture = LogCapture(log_queue, log_file_path=log_file_path)
        if capture_stdio:
            old_stdout = sys.stdout
            old_stderr = sys.stderr
            sys.stdout = log_capture
            sys.stderr = log_capture
        
        # Emit a boot marker early so the parent knows the worker started
        try:
            log_capture._append_file(f"[glossary-worker] started pid={os.getpid()}")
        except Exception:
            pass
        
        # ALSO capture logging module output
        import logging
        
        if capture_stdio:
            # Create a custom logging handler that writes to our log_capture
            class QueueLogHandler(logging.Handler):
                def __init__(self, log_capture):
                    super().__init__()
                    self.log_capture = log_capture
                
                def emit(self, record):
                    try:
                        msg = self.format(record)
                        self.log_capture.write(msg + '\n')
                    except Exception:
                        pass
        
            # Add our handler to the root logger and all existing loggers
            queue_handler = QueueLogHandler(log_capture)
            queue_handler.setLevel(logging.DEBUG)
        
            # Store original handlers so we can restore them later
            original_handlers = {}
        
            # Redirect root logger
            root_logger = logging.getLogger()
            original_handlers['root'] = root_logger.handlers[:]
            root_logger.handlers = [queue_handler]
        
            # Redirect unified_api_client logger specifically
            api_logger = logging.getLogger('unified_api_client')
            original_handlers['unified_api_client'] = api_logger.handlers[:]
            api_logger.handlers = [queue_handler]
            api_logger.setLevel(logging.DEBUG)
            api_logger.propagate = False  # Prevent propagation to root logger (avoid duplicates)
        
        # Set environment variables from parent process
        for key, value in env_vars.items():
            if isolate_env and os.environ.get(key) != str(value):
                saved_env[key] = os.environ.get(key)
            os.environ[key] = str(value)
            if key == 'GLOSSARY_MAX_SENTENCES':
                print(f"🔍 [DEBUG] Worker process setting GLOSSARY_MAX_SENTENCES to: '{value}'")
        
        # Import here to avoid circular imports
        import GlossaryManager
        
        # Create a log callback that uses the queue
        def queue_log_callback(msg):
            if log_queue:
                try:
                    log_queue.put(str(msg))
                except:
                    pass
            # Also capture locally
            captured_logs.append(str(msg))
        
        # Generate glossary using module function (not a class)
        print(f"📑 Starting glossary generation in subprocess...")
        result = GlossaryManager.save_glossary(output_dir, chapters_data, instructions,
                                               log_callback=queue_log_callback if capture_stdio else None)
        
        print(f"📑 Glossary generation completed")
        
        # Flush any remaining output
        log_capture.flush()
        
        # Restore stdout and stderr
        if capture_stdio:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        
        # Restore logging handlers
        if 'original_handlers' in locals():
            root_logger = logging.getLogger()
            root_logger.handlers = original_handlers.get('root', [])
            api_logger = logging.getLogger('unified_api_client')
            api_logger.handlers = original_handlers.get('unified_api_client', [])
        
        return {
            'success': True,
            'complete': bool(getattr(GlossaryManager.save_glossary, 'last_run_complete', False)),
            'result': result,
            'pid': os.getpid(),
            'logs': captured_logs
        }
        
    except Exception as e:
        import traceback
        
        # Restore stdout and stderr if needed
        if 'old_stdout' in locals():
            sys.stdout = old_stdout
        if 'old_stderr' in locals():
            sys.stderr = old_stderr
        
        error_msg = f"Glossary generation error: {str(e)}"
        captured_logs.append(f"📑 ❌ {error_msg}")
        
        return {
            'success': False,
            'error': error_msg,
            'traceback': traceback.format_exc(),
            'pid': os.getpid(),
            'logs': captured_logs
        }
    finally:
        # isolate_env: give the caller back the values env_vars replaced
        for key, previous in saved_env.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous

def generate_glossary_async(output_dir, chapters, instructions, extraction_workers=None):
    """
    Generate glossary asynchronously using ProcessPoolExecutor.
    
    This function completely bypasses the GIL by running in a separate process,
    ensuring the GUI remains fully responsive.
    """
    import concurrent.futures
    import multiprocessing
    
    # Ensure freeze support for Windows frozen executables
    try:
        multiprocessing.freeze_support()
    except Exception:
        pass
    
    # Determine worker count
    if extraction_workers is None:
        extraction_workers = int(os.getenv("EXTRACTION_WORKERS", "1"))
    
    if extraction_workers == 1:
        # Auto-detect optimal workers
        extraction_workers = min(multiprocessing.cpu_count() or 4, 4)
        print(f"📑 Auto-detected {extraction_workers} CPU cores for glossary generation")
    
    # Collect relevant environment variables
    env_vars = {}
    important_vars = [
        'EXTRACTION_WORKERS', 'GLOSSARY_MIN_FREQUENCY', 'GLOSSARY_MAX_NAMES',
        'GLOSSARY_MAX_TITLES', 'GLOSSARY_BATCH_SIZE', 'GLOSSARY_STRIP_HONORIFICS',
        'GLOSSARY_FUZZY_THRESHOLD', 'GLOSSARY_MAX_TEXT_SIZE', 'GLOSSARY_MAX_SENTENCES',
        'AUTO_GLOSSARY_PROMPT', 'GLOSSARY_USE_SMART_FILTER', 'GLOSSARY_USE_LEGACY_CSV',
        'GLOSSARY_PARALLEL_ENABLED', 'GLOSSARY_FILTER_MODE', 'GLOSSARY_SKIP_FREQUENCY_CHECK',
        'GLOSSARY_SKIP_ALL_VALIDATION', 'MODEL', 'API_KEY', 'OPENAI_API_KEY', 'GEMINI_API_KEY',
        'MAX_OUTPUT_TOKENS', 'GLOSSARY_TEMPERATURE', 'MANUAL_GLOSSARY', 'ENABLE_AUTO_GLOSSARY',
        'GLOSSARY_INCLUDE_BOOK_TITLE', 'EPUB_PATH', 'GLOSSARY_STOP_FILE',
        'GLOSSARY_SKIP_GENDER_TRACKING',
        'GLOSSARY_GENDER_NOISE_THRESHOLD', 'GLOSSARY_GENDER_TRACKING_BIAS',
        'GLOSSARY_ENABLE_RELATIONS_TRACKER', 'GLOSSARY_RELATIONS_HISTORY_MODE', 'GLOSSARY_RELATIONS_FIELD', 'GLOSSARY_PLACEHOLDER_TEXTS',
        'GLOSSARY_MINIMAL_INCLUDE_RELATIONS',
        'GLOSSARY_DESCRIPTION_TRACKER', 'GLOSSARY_DESCRIPTION_TRACKER_MODE', 'GLOSSARY_DESCRIPTION_TRACKER_CUSTOM_TYPES',
        'GLOSSARY_DESCRIPTION_TRACKER_MAX',
        'GLOSSARY_PARTIAL_RATIO_GENDER_ONLY', 'GLOSSARY_ALIAS_AWARE_NAME_MATCHING',
        'GLOSSARY_ALIAS_AWARE_GENDER_ONLY',
        # Batching configuration
        'BATCHING_MODE', 'BATCH_GROUP_SIZE', 'CONSERVATIVE_BATCHING', 'BATCH_TRANSLATION', 'BATCH_SIZE',
        # Thinking parameters for Gemini 3/2.5
        'GEMINI_THINKING_LEVEL', 'THINKING_BUDGET', 'GEMINI_SERVICE_TIER', 'GEMINI_LONG_DECODE',
        # Watchdog directory for cross-process API tracking
        'GLOSSARION_WATCHDOG_DIR'
    ]
    
    for var in important_vars:
        if var in os.environ:
            env_vars[var] = os.environ[var]
    
    if not mobile_runtime.processes_available():
        # Glossarion Mobile: no worker processes, so run the same worker in a
        # thread that leaves this process's stdout/logging and env alone.
        with mobile_runtime.make_pool_executor(1, thread_name_prefix="glossary-worker") as executor:
            future = executor.submit(
                generate_glossary_in_process,
                output_dir,
                chapters,
                instructions,
                env_vars,
                capture_stdio=False,
                isolate_env=True,
            )
            return future

    # Use ProcessPoolExecutor for true parallelism
    with concurrent.futures.ProcessPoolExecutor(max_workers=1) as executor:
        # Submit the task
        future = executor.submit(
            generate_glossary_in_process,
            output_dir,
            chapters,
            instructions,
            env_vars
        )
        
        # Return the future for the caller to monitor
        return future

def check_glossary_completion(future, timeout=0.01):
    """
    Check if glossary generation is complete without blocking.
    
    Args:
        future: Future object from generate_glossary_async
        timeout: Timeout in seconds for checking
    
    Returns:
        Tuple of (is_done, result_or_none)
    """
    try:
        if future.done():
            result = future.result(timeout=timeout)
            return True, result
        else:
            # Not done yet
            return False, None
    except concurrent.futures.TimeoutError:
        return False, None
    except Exception as e:
        # Error occurred
        return True, {'success': False, 'error': str(e)}
