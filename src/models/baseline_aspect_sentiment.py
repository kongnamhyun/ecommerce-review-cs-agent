"""Gold-aspect sentiment baseline entry point."""
if __package__:
    from .baseline_sentiment import run
else:
    from baseline_sentiment import run

if __name__ == '__main__':
    run('aspect')
