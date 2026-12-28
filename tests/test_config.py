from alice_ctf.config import AppConfig, load_config, normalize_language, save_config


def test_normalize_language_aliases() -> None:
    assert normalize_language("中文") == "zh"
    assert normalize_language("zh-CN") == "zh"
    assert normalize_language("english") == "en"
    assert normalize_language("英语") == "en"


def test_language_config_persists(tmp_path) -> None:
    path = tmp_path / "config.yml"

    save_config(AppConfig(language="zh"), path)

    assert load_config(path).language == "zh"
