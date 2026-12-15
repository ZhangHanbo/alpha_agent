"""List the methods of a running simulation Studio, without creating a job."""

from alpha_agent_sdk import StudioClient


if __name__ == "__main__":
    studio = StudioClient("http://127.0.0.1:8766")
    print(studio.harnesses.list())
    print(studio.environments.list())
