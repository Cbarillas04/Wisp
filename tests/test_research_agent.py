import pytest
from openai.types.conversations import conversation

from research_agent.research_agent import ResearchAgent
from shared.context_manager import ContextManager
from shared.conversation_manager import ConversationManager
from unittest.mock import patch

# Test 1: verify agent initialization
def test_research_agent_init(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
        patch('research_agent.research_agent.WebSearch') as mock_search:

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        assert research.search_sources == []
        assert research.ai == mock_ai.return_value
        assert research.web_search == mock_search.return_value
        assert research.contexts == context_manager
        assert research.conversations == conversation_manager
        # no conversation has been started yet
        assert research.conversation_id is None
        assert research.system_prompt

# Test 2: valid citations pass
def test_research_citation_valid(tmp_path):
    with patch('research_agent.research_agent.AIClient'), \
        patch('research_agent.research_agent.WebSearch'):

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)
        research.search_sources = [{"id": 1}, {"id": 2}, {"id": 3}]
        result = research.validate("""
            This answer [1] is contained the numbers used.
            Here is another use [2, 3].
        """)
        # Assure all ids are valid
        assert result["is_valid"] == True
        assert result["invalid_ids"] == []

# Test 3: Catches invalid citations
def test_research_citation_invalid(tmp_path):
    with patch('research_agent.research_agent.AIClient'), \
        patch('research_agent.research_agent.WebSearch'):

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)
        research.search_sources = [{"id": 1}, {"id": 2}, {"id": 3}]
        result = research.validate("""
            This answer [1] is contained the numbers used.
            Here is another use [2, 3, 5].
        """)
        # Assure at least one id is invalid and invalid id is identified
        assert result["is_valid"] == False
        assert result["invalid_ids"] == ["5"]

# Test 4: research request returns an answer with sources
def test_research_success(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
        patch('research_agent.research_agent.WebSearch') as mock_search:

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        # Fake web results
        search_results = [
            {
                "title": "Python",
                "url": "https://python.org",
                "content": "Python is a programming language"
            },
            {
                "title": "Python (programming language)",
                "url": "https://en.wikipedia.org/wiki/Python_(programming_language)",
                "content": """
                    Python is a high-level, general-purpose programming language that 
                    emphasizes code readability, simplicity, and ease-of-writing
                """
            }
        ]

        mock_search.return_value.search.return_value = search_results
        # Set the response with citations
        mock_ai.return_value.generate_response.return_value = {
            "content": "Python is a programming language[1][2]",
            "truncated": False
        }
        mock_ai.return_value.count_tokens.side_effect = len

        result = research.research("What is Python?")
        call = mock_ai.return_value.generate_response.call_args
        messages = call.args[0]
        msg_history = conversation_manager.get_messages(research.conversation_id)

        assert result["answer"] == "Python is a programming language[1][2]"
        # two sources found and are valid
        assert len(research.search_sources) == 2
        assert result["citations_validation"]["is_valid"] == True
        # verify search was called
        mock_search.return_value.search.assert_called_once_with(
            query = "What is Python?", max_results = 5
        )
        # verify the AI was called with a response cap
        mock_ai.return_value.generate_response.assert_called_once()
        assert call.kwargs["max_tokens"] == context_manager.max_response_tokens
        # System prompt was sent, then the question with its search results
        assert messages[0] == {
            "role": "system",
            "content": research.system_prompt
        }
        assert messages[1]["role"] == "user"
        assert "What is Python?" in messages[1]["content"]
        assert "https://python.org" in messages[1]["content"]
        # Only the question is saved as the user message
        assert msg_history[0][2] == "user"
        assert msg_history[0][3] == "What is Python?"
        # The saved answer lists the sources it used
        assert msg_history[1][2] == "assistant"
        assert msg_history[1][3].startswith("Python is a programming language[1][2]")
        assert "Sources:" in msg_history[1][3]
        assert "[1] Python - https://python.org" in msg_history[1][3]

# Test 5: behavior for when web search returns no results
def test_research_no_sources(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
        patch('research_agent.research_agent.WebSearch') as mock_search:

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)
        mock_search.return_value.search.return_value = []

        # Mock AI answer generation
        mock_ai.return_value.generate_response.return_value = {
            "content": "Not enough information to answer confidently [1]",
            "truncated": False
        }
        mock_ai.return_value.count_tokens.side_effect = len

        result = research.research("What is Python?")
        msg_history = conversation_manager.get_messages(research.conversation_id)

        assert result["answer"] == "Not enough information to answer confidently [1]"
        assert len(research.search_sources) == 0
        assert result["sources"] == []
        assert result["citations_validation"]["is_valid"] == False
        assert result["citations_validation"]["invalid_ids"] == ["1"]
        # verify the search was still called
        mock_search.return_value.search.assert_called_once_with(
            query = "What is Python?", max_results = 5
        )
        # verify the AI was still called
        mock_ai.return_value.generate_response.assert_called_once()
        # With no sources, the saved answer has no source list
        assert msg_history[1][3] == "Not enough information to answer confidently [1]"

# Test 6: Questions and answers are saved
def test_research_conversation_history(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
        patch('research_agent.research_agent.WebSearch') as mock_search:

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        # Mock found source
        search_results = [
            {
                "title": "Python",
                "url": "https://python.org",
                "content": "Python is a programming language"
            }
        ]

        mock_search.return_value.search.return_value = search_results
        # Set the responses with citations
        mock_ai.return_value.generate_response.side_effect = [
            {"content": "Python is a programming language [1]", "truncated": False},
            {"content": "Python is easy to read [1]", "truncated": False}
        ]
        mock_ai.return_value.count_tokens.side_effect = len

        assert research.conversation_id is None

        research.research("What is Python?")

        # Number of messages after first search (question, answer)
        msg_history = conversation_manager.get_messages(research.conversation_id)
        assert len(msg_history) == 2

        research.research("Why use Python?")

        # Number of messages after second search
        # (question1, answer1, question2, answer2)
        msg_history = conversation_manager.get_messages(research.conversation_id)
        assert len(msg_history) == 4
        # Verify the conversation's order
        assert msg_history[0][2] == "user"
        assert msg_history[0][3] == "What is Python?"
        assert msg_history[1][2] == "assistant"
        assert msg_history[1][3].startswith("Python is a programming language [1]")
        assert msg_history[2][2] == "user"
        assert msg_history[2][3] == "Why use Python?"
        assert msg_history[3][2] == "assistant"
        assert msg_history[3][3].startswith("Python is easy to read [1]")

        # Verify the system prompt and history were sent on the second request
        messages = mock_ai.return_value.generate_response.call_args_list[1].args[0]
        assert len(messages) == 4
        assert messages[0]["role"] == "system"
        # earlier question and answer come from the saved history
        assert messages[1]["content"] == "What is Python?"
        assert messages[2]["content"].startswith("Python is a programming language [1]")
        # newest question comes with its fresh search results
        assert "Why use Python?" in messages[3]["content"]
        assert "https://python.org" in messages[3]["content"]

# Test 7: Truncation notice is appended
def test_research_truncated_response(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
            patch('research_agent.research_agent.WebSearch') as mock_search:
        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        # Mock found source
        search_results = [
            {
                "title": "Python",
                "url": "https://python.org",
                "content": "Python is a programming language"
            }
        ]
        mock_search.return_value.search.return_value = search_results

        mock_ai.return_value.generate_response.side_effect = [
            {"content": "Python is a programming lan", "truncated": True},
        ]
        mock_ai.return_value.count_tokens.side_effect = len

        result = research.research("What is Python?")
        msg_history = conversation_manager.get_messages(research.conversation_id)

        assert result["answer"] == (
            "Python is a programming lan\n\n"
            "[Response was cut off at the token limit.]"
        )
        assert msg_history[1][3] == result["answer"] + research.sources_footer()

# Test 8: Max token limit is applied
def test_research_max_token_limit(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
            patch('research_agent.research_agent.WebSearch') as mock_search:

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        search_results = [
            {
                "title": "Python",
                "url": "https://python.org",
                "content": "Python is a programming language"
            }
        ]
        mock_search.return_value.search.return_value = search_results

        mock_ai.return_value.count_tokens.side_effect = len
        mock_ai.return_value.generate_response.return_value = {
            "content": "Python is a programming language",
            "truncated": False
        }

        research.research("What is Python?")

        mock_ai.return_value.generate_response.assert_called_once()
        assert (
            mock_ai.return_value.generate_response.call_args.kwargs["max_tokens"]
            == context_manager.max_response_tokens
        )

# Test 9: footer is saved
def test_research_footer_saved(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
            patch('research_agent.research_agent.WebSearch') as mock_search:
        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        search_results = [
            {
                "title": "Python",
                "url": "https://python.org",
                "content": "Python is a programming language"
            }
        ]
        mock_search.return_value.search.return_value = search_results

        mock_ai.return_value.count_tokens.side_effect = len
        mock_ai.return_value.generate_response.return_value = {
            "content": "Python is a programming language",
            "truncated": False
        }

        result = research.research("What is Python?")
        msg_history = conversation_manager.get_messages(research.conversation_id)

        assert "[1] Python - https://python.org" in msg_history[1][3]
        assert len(msg_history) == 2

# Test 10: No messages saved if generation failure
def test_research_generation_failure(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
            patch('research_agent.research_agent.WebSearch') as mock_search:
        context_manager = ContextManager(40,1,1,1,1)
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)

        # Mock found source
        search_results = [
            {
                "title": "Python",
                "url": "https://python.org",
                "content": "Python is a programming language"
            }
        ]
        mock_search.return_value.search.return_value = search_results

        mock_ai.return_value.count_tokens.side_effect = len

        with pytest.raises(ValueError, match = "System prompt exceeds the prompt budget"):
            research.research("What is Python?")

        msg_history = conversation_manager.get_messages(research.conversation_id)
        assert len(msg_history) == 0

# Test 11: Existing conversation can be loaded
def test_load_conversations(tmp_path):
    with patch('research_agent.research_agent.AIClient') as mock_ai, \
            patch('research_agent.research_agent.WebSearch') as mock_search:
        context_manager = ContextManager(40,1,1,1,1)
        conversation_manager = ConversationManager(tmp_path / "test.db")

        research = ResearchAgent(context_manager, conversation_manager)
        research.create_conversation("Python")
        conversation_manager.create_message(research.conversation_id, "User", "What is Python?" )

        result = research.load_conversation(research.conversation_id)
        messages = conversation_manager.get_messages(research.conversation_id)

        assert result is not None
        assert result[0] == research.conversation_id
        assert messages[0][3] == "What is Python?"
        assert research.conversation_id == research.conversation_id
        assert research.conversation_id in context_manager.contexts

# Test 12: Conversation and its context can be deleted
def test_delete_conversation(tmp_path):
    with patch('research_agent.research_agent.AIClient'), \
            patch('research_agent.research_agent.WebSearch'):

        context_manager = ContextManager()
        conversation_manager = ConversationManager(tmp_path / "test.db")
        research = ResearchAgent(context_manager, conversation_manager)

        last_id = research.create_conversation("Python")
        conversation_manager.create_message(last_id, "user", "What is Python?")

        assert conversation_manager.get_conversation(last_id) is not None
        assert last_id in context_manager.contexts
        research.delete_conversation(last_id)
        assert conversation_manager.get_conversation(last_id) is None
        assert conversation_manager.get_messages(last_id) == []
        assert last_id not in context_manager.contexts
        assert research.conversation_id is None
        with pytest.raises(ValueError, match="No conversation with that ID"):
            research.load_conversation(last_id)