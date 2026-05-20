from pathlib import Path

import kagglehub


COMPETITION = "home-credit-default-risk"
RAW_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    path = kagglehub.competition_download(
        COMPETITION,
        output_dir=str(RAW_DATA_DIR),
    )

    print(f"Competition files downloaded to: {path}")
    print(f"Raw data folder: {RAW_DATA_DIR}")


if __name__ == "__main__":
    main()
