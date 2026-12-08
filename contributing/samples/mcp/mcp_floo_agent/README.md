This agent connects to Floo's remote MCP server via Streamable HTTP.

Floo (https://getfloo.com) lets agents build and run production web apps:
hosting, Postgres, auth, scheduled jobs and storage, managed through MCP.
Docs: https://getfloo.com/docs/guides/mcp

There is no local server to start. Set your Floo API key first (the server
also supports OAuth):

```bash
export FLOO_KEY="your Floo API key"
```

To run this agent:

```bash
adk web contributing/samples/mcp
```

Then select **mcp_floo_agent** from the list and try prompts like:

- "List my Floo orgs and apps."
- "Create a new app and deploy it, then show me the deploy logs."
