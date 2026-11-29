"""Explicit future launcher; never starts training on import or without opt-in."""
if __name__=='__main__':
    import sys
    if '--train-bridge25' not in sys.argv:
        raise SystemExit('No training started. Explicit --train-bridge25 is required.')
    sys.argv.remove('--train-bridge25')
    from bridge25 import register
    register()
    from mlagents.trainers.learn import main
    main()
