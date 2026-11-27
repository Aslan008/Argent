import sys
import importlib.util
from pathlib import Path
from argent.ui import print_system, print_error
from argent.config import get_hooks_dir, get_disabled_plugins

def get_global_hooks_dir() -> Path:
    """Returns the path to the global plugins directory (configurable)."""
    # Use config-specified dir or default to ~/.argent/hooks/
    hook_dir_str = get_hooks_dir()
    hook_dir = Path(hook_dir_str).expanduser().resolve()
    hook_dir.mkdir(parents=True, exist_ok=True)
    return hook_dir

class HookManager:
    """Manages dynamic loading and execution of custom user plugins (hooks)."""
    
    def __init__(self):
        self.hooks_dir = get_global_hooks_dir()
        self._plugins = []
        self._loaded_signature = None
        self._load_plugins()

    @staticmethod
    def _signature(directory: Path) -> tuple:
        """What the plugin set is made of: the directory, each plugin file with its stamp, and the
        disabled list. Two equal signatures mean a reload would load exactly the same thing."""
        files = []
        try:
            for item in sorted(directory.iterdir()):
                if item.is_file() and item.suffix == ".py" and not item.name.startswith("_"):
                    st = item.stat()
                    files.append((item.name, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
        return (str(directory), tuple(files), tuple(sorted(get_disabled_plugins())))

    def reload_if_changed(self, quiet: bool = True) -> bool:
        """Pick up a plugin that was added, edited, removed, enabled or disabled since the last load.
        Cheap when nothing changed (one directory listing). Returns whether it reloaded."""
        try:
            directory = get_global_hooks_dir()
        except Exception:
            return False
        if self._signature(directory) == self._loaded_signature:
            return False
        self.hooks_dir = directory
        self._load_plugins(quiet=quiet)
        return True

    def _load_plugins(self, quiet: bool = False):
        """Discovers and loads all .py files in the hooks directory."""
        if not self.hooks_dir.exists():
            self._plugins = []
            self._loaded_signature = self._signature(self.hooks_dir)
            return
            
        # Add to sys.path so plugins can import each other
        sys.path.insert(0, str(self.hooks_dir))
        
        loaded_count = 0
        self._plugins = [] # Clear existing plugins
        
        disabled_plugins = get_disabled_plugins()
        
        for item in self.hooks_dir.iterdir():
            if item.is_file() and item.suffix == ".py" and not item.name.startswith("_"):
                plugin_name = item.stem
                
                if plugin_name in disabled_plugins:
                    continue
                    
                try:
                    # Invalidate cache to allow reloading same-named modules from different paths
                    if plugin_name in sys.modules:
                        del sys.modules[plugin_name]
                        
                    spec = importlib.util.spec_from_file_location(plugin_name, str(item))
                    if spec and spec.loader:
                        module = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(module)
                        self._plugins.append(module)
                        loaded_count += 1
                except Exception as e:
                    print_error(f"Failed to load plugin '{item.name}': {e}")
                    
        # Remove from sys.path to avoid polluting the host app imports unnecessarily
        if str(self.hooks_dir) in sys.path:
            sys.path.remove(str(self.hooks_dir))
            
        self._loaded_signature = self._signature(self.hooks_dir)
        if loaded_count > 0 and not quiet:
            print_system(f"Loaded {loaded_count} global plugin(s) from {self.hooks_dir}")

    def reload_plugins(self, new_dir=None):
        """Reloads all plugins from the current or a new directory."""
        if new_dir:
            self.hooks_dir = Path(new_dir).expanduser().resolve()
            self.hooks_dir.mkdir(parents=True, exist_ok=True)
        else:
            self.hooks_dir = get_global_hooks_dir()
            
        # Clear existing module cache for loaded plugins to force fresh imports
        self._load_plugins()

    def list_plugins(self) -> list[dict]:
        """List all discovered plugins with their enabled status."""
        if not self.hooks_dir.exists():
            return []
        disabled = set(get_disabled_plugins())
        plugins = []
        for item in sorted(self.hooks_dir.iterdir(), key=lambda p: p.name.lower()):
            if item.is_file() and item.suffix == ".py" and not item.name.startswith("_"):
                plugins.append({
                    "name": item.stem,
                    "enabled": item.stem not in disabled,
                    "path": str(item),
                })
        return plugins

    def toggle_plugin(self, name: str) -> bool:
        """Enable or disable a plugin by stem name and reload hooks."""
        from argent.config import set_disabled_plugins

        disabled = list(get_disabled_plugins())
        if name in disabled:
            disabled = [p for p in disabled if p != name]
            enabled = True
        else:
            disabled.append(name)
            enabled = False
        set_disabled_plugins(disabled)
        self.reload_plugins()
        return enabled

    def delete_plugin(self, name: str) -> bool:
        """Delete plugin `.py` file from hooks_dir and reload hooks."""
        from argent.config import set_disabled_plugins

        target = self.hooks_dir / f"{name}.py"
        if not target.is_file():
            return False
        target.unlink()
        disabled = [p for p in get_disabled_plugins() if p != name]
        set_disabled_plugins(disabled)
        self.reload_plugins()
        return True

    def call_hook(self, event_name: str, *args, **kwargs):
        """
        Calls a specific event on all loaded plugins that implement it.
        Returns a list of results from all plugins that handled the event.
        For boolean events (like on_tool_call), you may want to parse the results.
        For modifier events (like pre_prompt), you'll want to use `call_modifier_hook`.
        """
        results = []
        for plugin in self._plugins:
            if hasattr(plugin, event_name) and callable(getattr(plugin, event_name)):
                try:
                    func = getattr(plugin, event_name)
                    res = func(*args, **kwargs)
                    results.append(res)
                except Exception as e:
                    print_error(f"Plugin '{plugin.__name__}' failed during '{event_name}': {e}")
        return results

    def call_modifier_hook(self, event_name: str, initial_value, *args, **kwargs):
        """
        Passes a value sequentially through all plugins that implement the event.
        Useful for modifying strings (like user prompts).
        """
        current_value = initial_value
        for plugin in self._plugins:
            if hasattr(plugin, event_name) and callable(getattr(plugin, event_name)):
                try:
                    func = getattr(plugin, event_name)
                    # The event signature must be: func(current_value, *args, **kwargs) -> modified_value
                    modified_value = func(current_value, *args, **kwargs)
                    if modified_value is not None:
                        current_value = modified_value
                except Exception as e:
                    print_error(f"Plugin '{plugin.__name__}' failed during '{event_name}': {e}")
        return current_value

    def get_custom_commands(self) -> dict:
        """
        Discovers all functions in plugins that start with 'command_'.
        Returns a dictionary mapping command strings (e.g. 'deploy') to the function.
        """
        commands = {}
        for plugin in self._plugins:
            for attr_name in dir(plugin):
                if attr_name.startswith("command_"):
                    func = getattr(plugin, attr_name)
                    if callable(func):
                        # command_deploy -> deploy
                        cmd_name = attr_name[len("command_"):]
                        commands[cmd_name] = func
        return commands

# Singleton instance
hook_manager = HookManager()
