"""Explicit launcher for FUTURE corrected BC training; never starts on import."""
if __name__ == '__main__':
    import sys
    if '--train-corrected-bc' not in sys.argv:
        raise SystemExit('No training started. Explicit --train-corrected-bc required.')
    sys.argv.remove('--train-corrected-bc')
    from bc_corrected16.pipeline import install
    install()
    from mlagents.trainers.learn import main
    main()
