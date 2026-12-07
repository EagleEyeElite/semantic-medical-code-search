from example_package.main import main


class TestBasicFunctionality:
    """Basic functionality tests."""

    def test_addition(self) -> None:
        """Test that 1+1 equals 2."""
        assert 1 + 1 == 2

    def test_main_runs(self) -> None:
        """Test that main function runs without errors."""
        main()
