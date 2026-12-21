"""Offline compatibility checks for the deprecated flaml.autogen package."""

import json

import pytest


def test_registered_reply_without_model_or_code_execution():
    from flaml.autogen import ConversableAgent

    options = dict(llm_config=False, code_execution_config=False, human_input_mode="NEVER")
    sender = ConversableAgent("sender", max_consecutive_auto_reply=0, **options)
    recipient = ConversableAgent("recipient", **options)
    recipient.register_reply(
        sender, lambda recipient, messages, sender, config: (True, messages[-1]["content"].upper())
    )
    recipient.register_reply("someone_else", lambda *args, **kwargs: (True, "wrong sender"))
    sender.initiate_chat(recipient, message="hello")
    assert sender.last_message(recipient)["content"] == "HELLO"
    assert len(sender.chat_messages[recipient]) == 2
    with pytest.raises(ValueError):
        recipient.receive({"message": "invalid"}, sender)
    assert len(recipient.chat_messages[sender]) == 2


def test_config_list_filters_models_from_file_and_environment(tmp_path, monkeypatch):
    from flaml.autogen import config_list_from_json

    configs = [{"model": "first"}, {"model": "second"}]
    name = "FLAML_TEST_CONFIG_LIST"
    monkeypatch.delenv(name, raising=False)
    (tmp_path / name).write_text(json.dumps(configs), encoding="utf-8")
    assert config_list_from_json(name, file_location=tmp_path, filter_dict={"model": ["second"]}) == configs[1:]
    monkeypatch.setenv(name, json.dumps([{"model": "third"}, {"model": "fourth"}]))
    assert config_list_from_json(name, file_location=tmp_path, filter_dict={"model": ["third"]}) == [{"model": "third"}]


def test_local_function_arguments():
    from flaml.autogen import ConversableAgent

    agent = ConversableAgent(
        "agent", llm_config=False, code_execution_config=False, function_map={"double": lambda x: 2 * x}
    )
    call = {"name": "double", "arguments": '{"x": 3}'}
    reply = agent.generate_reply(messages=[{"role": "assistant", "function_call": call}])
    assert reply["content"] == "6"
    success, result = agent.execute_function({"name": "double", "arguments": "{x: 3}"})
    assert not success and "json" in result["content"]


def test_group_chat_reset_clears_history():
    from flaml.autogen import ConversableAgent, GroupChat, GroupChatManager

    options = dict(llm_config=False, code_execution_config=False, human_input_mode="NEVER")
    alice = ConversableAgent("alice", **options)
    bob = ConversableAgent("bob", default_auto_reply="hello", **options)
    group = GroupChat(agents=[alice, bob], messages=[], max_round=2)
    manager = GroupChatManager(groupchat=group, llm_config=False, code_execution_config=False)
    alice.initiate_chat(manager, message="hi")
    assert [message["content"] for message in group.messages] == ["hi", "hello"]
    manager.reset()
    assert not group.messages


def test_extract_code_preserves_language_and_order():
    from flaml.autogen.code_utils import UNKNOWN, extract_code, infer_lang

    message = "Example:\n```python\nprint(1)\n```\n```sh\necho done\n```"
    assert extract_code(message) == [("python", "print(1)"), ("sh", "echo done")]
    assert extract_code("plain text") == [(UNKNOWN, "plain text")]
    assert infer_lang("print(1)") == "python"
    assert infer_lang("python example.py") == "sh"


def test_prompt_conversion_and_opt_in_formatting():
    from flaml.autogen import ChatCompletion, Completion

    args = dict(context={"name": "Ada"}, config={"model": "example"}, prompt="Hello {name}")
    assert ChatCompletion._construct_params(**args)["messages"] == [{"role": "user", "content": "Hello {name}"}]
    assert Completion._construct_params(**args)["prompt"] == "Hello {name}"
    assert Completion._construct_params(**args, allow_format_str_template=True)["prompt"] == "Hello Ada"
