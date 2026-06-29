from pathlib import Path
import requests


links = [
    "https://code.s3.yandex.net/deep-learning/cheburashka_1.png?etag=c5d0692223b9a83575ef4ccee9679c54",
    "https://code.s3.yandex.net/deep-learning/cheburashka_2.png?etag=dc3c5bb94cd1571c0ce7cc5a540500ab",
    "https://code.s3.yandex.net/deep-learning/cheburashka_3.png?etag=3bd86d39bacaf6d71daa580b676212fa",
]

data_root = Path("data") / "train"
data_root.mkdir(parents=True, exist_ok=True)


def main() -> None:
    for e, link in enumerate(links):
        try:
            response = requests.get(url=link, timeout=10)

            if response.status_code == 200:
                file_extension = ".png"

                file_path = f"cheburashka_{e}{file_extension}"

                with open(data_root / file_path, "wb") as file:
                    _ = file.write(response.content)
        except Exception as e:
            print(f"Не удалось скачать: {link}")
            raise e


if __name__ == "__main__":
    main()
