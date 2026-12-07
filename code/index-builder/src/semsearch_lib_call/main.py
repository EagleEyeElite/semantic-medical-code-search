"""Test script to verify core-lib integration."""

from example_package.main import main as core_main


def main() -> None:
    """Test importing and using core-lib package."""
    print("Testing core-lib integration...")
    print("=" * 50)

    # Call the main function from core-lib
    core_main()

    print("=" * 50)
    print("Integration test successful! Changes to core-lib will be reflected here.")


if __name__ == "__main__":
    main()
