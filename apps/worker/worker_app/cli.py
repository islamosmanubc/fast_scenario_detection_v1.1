import json

from worker_app.tasks import health


def main() -> None:
    payload = health()
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
