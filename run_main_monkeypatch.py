import argparse
import os
import sys


def main():
	parser = argparse.ArgumentParser()
	parser.add_argument('--weights', required=True)
	parser.add_argument('--query', required=True)
	parser.add_argument('--video', required=True)
	args = parser.parse_args()

	# Create a small shim that sets environment variables read by main.py via tkinter dialogs.
	# We monkey-patch tkinter.filedialog to return our provided paths before importing main.py.
	import types
    
	class _FD:
		@staticmethod
		def askopenfilename(**kwargs):
			# Decide which file path to return based on title/filetypes
			title = (kwargs or {}).get('title', '') or (kwargs or {}).get('parent', '')
			# main.py asks first for BEST_PT then for QUERY then VIDEO in that order
			# We keep internal state using attributes on the module
			state = getattr(_FD, '_state', 0)
			if state == 0:
				_FD._state = 1
				return args.weights
			elif state == 1:
				_FD._state = 2
				return args.query
			else:
				_FD._state = 3
				return args.video

	# Build a fake tkinter module with filedialog
	tk = types.SimpleNamespace()
	filedialog = types.SimpleNamespace(askopenfilename=_FD.askopenfilename)
	tk.filedialog = filedialog
	# Root object used in main.py
	class _Root:
		def withdraw(self):
			pass
		def destroy(self):
			pass
	
	tk.Tk = lambda: _Root()
	# Install into sys.modules before importing main.py
	sys.modules['tkinter'] = tk
	sys.modules['tkinter.filedialog'] = filedialog

	# Also ensure PosixPath/WindowsPath compatibility remains as in main.py
	# Now import main.py; its top-level will run using our monkey-patched dialogs
	import importlib.util
	main_path = os.path.join(os.path.dirname(__file__), 'main.py')
	spec = importlib.util.spec_from_file_location('main_monkey', main_path)
	mod = importlib.util.module_from_spec(spec)
	sys.modules['main_monkey'] = mod
	spec.loader.exec_module(mod)


if __name__ == '__main__':
	main()


