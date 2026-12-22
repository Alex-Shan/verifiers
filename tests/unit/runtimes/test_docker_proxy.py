import pytest

from verifiers.v1.runtimes.backends.docker import DockerBackend, DockerConfig

PROXY = "http://host.docker.internal:17890"


def test_proxy_is_opt_in(monkeypatch):
    monkeypatch.delenv("VERIFIERS_DOCKER_HOST_PROXY", raising=False)
    backend = DockerBackend(DockerConfig())
    assert backend._upstream_proxy is None
    assert backend._setup_proxy_env() == {}


def test_proxy_override_and_task_policy(monkeypatch):
    monkeypatch.setenv("VERIFIERS_DOCKER_HOST_PROXY", PROXY)
    assert DockerConfig().host_proxy == PROXY
    assert DockerConfig(host_proxy=None).host_proxy is None
    assert DockerBackend(DockerConfig())._setup_proxy_env()["https_proxy"] == PROXY
    restricted = DockerBackend(DockerConfig(allow=[]))
    assert restricted._upstream_proxy == PROXY
    assert restricted._setup_proxy_env() == {}
    restricted.info.borrowed = True
    assert restricted._upstream_proxy is None


@pytest.mark.parametrize(
    "url", ["file:///tmp", "http://", "https://host:0", "http://host/path"]
)
def test_reject_invalid_proxy(monkeypatch, url):
    monkeypatch.setenv("VERIFIERS_DOCKER_HOST_PROXY", url)
    with pytest.raises(ValueError):
        DockerConfig()
