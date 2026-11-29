import re
from shared.ai_client import AIClient
from shared.web_search import WebSearch

class ResearchAgent:
    def __init__(self, context_manager, conversation_manager):
        self.search_sources = []
        self.ai = AIClient()
        self.web_search = WebSearch()
        self.contexts = context_manager
        self.conversations = conversation_manager
        self.conversation_id = None
        self.search_context_budget = 3500
        self.max_source_tokens = 700
        self.source_overhead = 50
        self.min_source_tokens = 100

        # Assign agent behavior
        self.system_prompt = """
        You are a researcher's aid
        
        You responsibilities are to:
        - Explain technical concepts clearly.
        - Research and compare technologies approaches.
        - Break complex problems into manageable steps.
        - Distinguish established facts from assumptions.
        - Use the provided web search results when answering.
        - Cite sources using their titles and urls.
        - Cite claims using numbered references such as [1], [2].
        - Never invent sources, citations, or facts.
        - State when supplied sources wasn't enough to generate a confident answer
        - Only respond in English
        
        Be accurate and structured.
        """

    # Validate that all AI-generated citations are connected to a valid source
    def validate(self, answer):
        # Ignore code, so (x[0]) would not be false flagged
        text = re.sub(r"```.*?```", "", answer, flags=re.DOTALL)
        text = re.sub(r"`[^`\n]*`", "", text)

        cited = []
        for group in re.findall(r"\[(\d+(?:,\s*\d+)*)\]", text):
            for citation in group.split(","):
                cited.append(citation.strip())

        valid_ids = {str(source["id"]) for source in self.search_sources}
        invalid_ids = [cite for cite in cited if cite not in valid_ids]

        return {"is_valid": not invalid_ids, "invalid_ids": invalid_ids}

    # Truncate the text down to roughly the max for a site
    def truncate_text(self, text, max_tokens, max_iterations = 5):
        tokens = self.ai.count_tokens(text)
        if tokens <= max_tokens:
            return text

        # Guess of text needed to be truncated
        ratio = len(text) / tokens
        cut = int(max_tokens * ratio * 0.9)

        for _ in range(max_iterations):
            cut = max(1, min(cut, len(text) - 1))
            candidate = text[:cut].rstrip() + "..."
            candidate_tokens = self.ai.count_tokens(candidate)

            if candidate_tokens <= max_tokens:
                return candidate

            # If too large cut it
            new_cut = int(cut * max_tokens / candidate_tokens * 0.95)
            # Check if the new cut decreases size compared to original cut
            cut = min(cut - 1, new_cut)

        # Guaranteed backup that will continue until it fits
        cut = min(cut, len(text) - 1)
        while cut > 0:
            candidate = text[:cut].rstrip() + "..."
            candidate_tokens = self.ai.count_tokens(candidate)

            if candidate_tokens <= max_tokens:
                return candidate, candidate_tokens

            cut = cut // 2

        candidate = "..."
        candidate_tokens = self.ai.count_tokens(candidate)

        if candidate_tokens <= max_tokens:
            return candidate, candidate_tokens

        return ""

    # Keep best sources that fit within budget
    def fit_sources(self, search_results):
        sources = []
        ranking = sorted(search_results, key=lambda s: s.get("score", 0), reverse=True)
        token_budget = self.search_context_budget
        for site in ranking:
            # Skip sources with missing content
            text = site.get("content") or ""
            if not text.strip():
                continue

            source_data = {
                "id": len(sources) + 1,
                "title": site["title"],
                "url": site["url"],
                "content": ""
            }

            # Get tokens used by Header formatting
            header_tokens = self.ai.count_tokens(self.format_source(source_data) + "\n\n")
            allowed = min(self.max_source_tokens, token_budget) - header_tokens
            if allowed < self.min_source_tokens:
                break

            content = self.truncate_text(text, allowed)
            source_data["content"] = content

            # Cost = header + content
            actual_cost = self.ai.count_tokens(self.format_source(source_data) + "\n\n")
            if actual_cost > token_budget:
                break

            sources.append(source_data)
            token_budget -= actual_cost
            if token_budget <= 0:
                break

        return sources

    # Format a source
    @staticmethod
    def format_source(source):
        return (
            f"Source ID: [{source['id']}]\n"
            f"Title: {source['title']}\n"
            f"URL: {source['url']}\n"
            f"Content: {source['content']}"
        )

    # Format the numbered sources for this turn's prompt
    def format_all_sources(self):
        return "\n\n".join(self.format_source(s) for s in self.search_sources)

    # Compact and structure the searched sources
    def sources_footer(self):
        if not self.search_sources:
            return ""
        lines = [f"[{s['id']}] {s['title']} - {s['url']}" for s in self.search_sources]
        return "\n\nSources:\n" + "\n".join(lines)

    # Create a conversation
    def create_conversation(self, title):
        conversation_id = self.conversations.create_conversation(title)
        self.conversation_id = conversation_id
        self.contexts.create_context(conversation_id)
        return conversation_id

    # Open a conversation
    def load_conversation(self, conversation_id):
        result = self.conversations.get_conversation(conversation_id)
        if result is None:
            raise ValueError("No conversation with that ID")

        self.conversation_id = conversation_id
        # ensure that context exists, otherwise it just creates one
        self.contexts.create_context(conversation_id)

        return result

    # Delete a conversation + its context
    def delete_conversation(self, conversation_id):
        result = self.conversations.get_conversation(conversation_id)
        if result is None:
            raise ValueError("No conversation with that ID")

        self.conversations.delete_conversation(conversation_id)
        self.contexts.delete_context(conversation_id)
        if self.conversation_id == conversation_id:
            self.conversation_id = None

    def research(self, question):
        if self.conversation_id is None:
            self.create_conversation(question[:60])

        # Search for context
        search_results = self.web_search.search(
            query = question,
            max_results = 5
        )

        # Store each source with numbered ids
        self.search_sources = self.fit_sources(search_results)

        # Retrieve message history; add this turn's question + sources
        msg_history = self.conversations.get_messages(self.conversation_id)
        conversation_messages = [{"role": message[2], "content": message[3]} for message in msg_history]
        conversation_messages.append({
            "role": "user",
            "content": f"Question: {question}\n\nWeb search results:\n{self.format_all_sources()}"
        })

        # Select messages within our budget
        messages = self.contexts.select_messages(self.system_prompt, conversation_messages, self.ai.count_tokens)

        # Send the messages to the AI
        result = self.ai.generate_response(messages, max_tokens=self.contexts.max_response_tokens)
        response = result["content"]

        # Check for response cut off
        if result["truncated"]:
            response += "\n\n[Response was cut off at the token limit.]"

        # Validate citations
        citations = self.validate(response)

        # Save the question and the answer (with a compact source list)
        self.conversations.create_message(self.conversation_id, "user", question)
        self.conversations.create_message(
            self.conversation_id, "assistant", response + self.sources_footer()
        )

        return {
            "answer": response,
            "sources": self.search_sources,
            "citations_validation": citations
        }
