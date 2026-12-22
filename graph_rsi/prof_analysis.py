"""Keep the standalone Prof CLI available at its original module path."""
from .tools.profiler.analysis import main

if __name__ == "__main__":
    main()
