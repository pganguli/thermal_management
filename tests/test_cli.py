import pytest

from holosched.cli import parse_args


@pytest.mark.parametrize("height,width", [(144, 256), (1088, 1920), (16, 16)])
def test_model_size_multiple_of_16_accepted(height, width):
    args = parse_args(["--scheme", "concurrent", "--height", str(height), "--width", str(width)])
    assert (args.height, args.width) == (height, width)


@pytest.mark.parametrize(
    "flag,value", [("--height", "1080"), ("--height", "136"), ("--width", "250"), ("--width", "0")]
)
def test_model_size_not_multiple_of_16_rejected(flag, value, capsys):
    with pytest.raises(SystemExit):
        parse_args(["--scheme", "concurrent", flag, value])
    assert f"{flag} must be a positive multiple of 16" in capsys.readouterr().err
