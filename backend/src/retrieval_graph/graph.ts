import { StateGraph, START, END } from '@langchain/langgraph';
import { AgentStateAnnotation } from './state.js';
import { makeRetriever } from '../shared/retrieval.js';
import { formatDocs } from './utils.js';
import { HumanMessage } from '@langchain/core/messages';
import { RESPONSE_SYSTEM_PROMPT } from './prompts.js';
import { RunnableConfig } from '@langchain/core/runnables';
import {
  AgentConfigurationAnnotation,
  ensureAgentConfiguration,
} from './configuration.js';
import { loadChatModel } from '../shared/utils.js';

async function retrieveDocuments(
  state: typeof AgentStateAnnotation.State,
  config: RunnableConfig,
): Promise<typeof AgentStateAnnotation.Update> {
  console.log('--- retrieveDocuments --- query:', state.query);
  const retriever = await makeRetriever(config);
  const response = await retriever.invoke(state.query);
  console.log('--- retrieveDocuments --- found', response.length, 'documents');

  return { documents: response };
}

async function generateResponse(
  state: typeof AgentStateAnnotation.State,
  config: RunnableConfig,
): Promise<typeof AgentStateAnnotation.Update> {
  const configuration = ensureAgentConfiguration(config);
  const context = formatDocs(state.documents);
  const model = await loadChatModel(configuration.queryModel);
  const promptTemplate = RESPONSE_SYSTEM_PROMPT;

  const formattedPrompt = await promptTemplate.invoke({
    question: state.query,
    context: context,
  });

  const userHumanMessage = new HumanMessage(state.query);

  // Create a human message with the formatted prompt that includes context
  const formattedPromptMessage = new HumanMessage(formattedPrompt.toString());

  const messageHistory = [...state.messages, formattedPromptMessage];

  console.log('--- generateResponse --- calling LLM with model:', configuration.queryModel);
  const startTime = Date.now();

  try {
    const response = await model.invoke(messageHistory);
    console.log('--- generateResponse --- LLM responded in', Date.now() - startTime, 'ms');

    // Return both the current query and the AI response
    return { messages: [userHumanMessage, response] };
  } catch (error) {
    console.error('--- generateResponse --- LLM ERROR after', Date.now() - startTime, 'ms:', error);
    throw error;
  }
}

// Simplified graph: Skip routing, always retrieve then generate
// This eliminates one full LLM round-trip, cutting response time ~in half
const builder = new StateGraph(
  AgentStateAnnotation,
  AgentConfigurationAnnotation,
)
  .addNode('retrieveDocuments', retrieveDocuments)
  .addNode('generateResponse', generateResponse)
  .addEdge(START, 'retrieveDocuments')
  .addEdge('retrieveDocuments', 'generateResponse')
  .addEdge('generateResponse', END);

export const graph = builder.compile().withConfig({
  runName: 'RetrievalGraph',
});
