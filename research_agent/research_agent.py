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

    # Format the sources
    def format_sources(self):
        sources = []
        for site in self.search_sources:
            sources.append(
                f"Source ID: [{site['id']}]\n"
                f"Title: {site['title']}\n"
                f"URL: {site['url']}\n"
                f"Content: {site['content']}"
            )
        return "\n\n".join(sources)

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
        self.search_sources = []
        for i, source in enumerate(search_results, start = 1):
            self.search_sources.append({
                "id": i,
                "title": source['title'],
                "url": source['url'],
                "content": source['content']
            })

        # Retrieve message history; add this turn's question + sources
        msg_history = self.conversations.get_messages(self.conversation_id)
        conversation_messages = [{"role": message[2], "content": message[3]} for message in msg_history]
        conversation_messages.append({
            "role": "user",
            "content": f"Question: {question}\n\nWeb search results:\n{self.format_sources()}"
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
