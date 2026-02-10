// Suppress AI SDK warning logs
global.AI_SDK_LOG_WARNINGS = false;

import { generateText, Output } from "ai";
import { openrouter } from "./services";
import { ActivityTracker, ModelCallOptions, ResearchState } from "./types";
import { MAX_RETRY_ATTEMPTS, RETRY_DELAY_MS } from "./constants";
import { delay } from "./utils";


export async function callModel<T>({
  model, prompt, system, schema, activityType = "generate"
}: ModelCallOptions<T>,
  researchState: ResearchState, activityTracker: ActivityTracker): Promise<T | string> {

  let attempts = 0;
  let lastError: Error | null = null;

  while (attempts < MAX_RETRY_ATTEMPTS) {
    try {
      if (schema) {
        // Use generateObject for schema-based output
        const safePrompt = prompt.length > 3000 ? prompt.slice(0, 3000) : prompt;
        // @ts-expect-error: TypeScript generic mismatch workaround
        const { object, usage } = await (await import("ai")).generateObject({
          model: openrouter(model) as any,
          prompt: safePrompt,
          system,
          schema: schema
        });

        researchState.tokenUsed += usage.totalTokens ?? 0;
        researchState.completedSteps++

        return object as T;
      } else {
        // Use generateText for plain text output
        const safePrompt = prompt.length > 12000 ? prompt.slice(0, 12000) : prompt;
        const { text, usage } = await (await import("ai")).generateText({
          model: openrouter(model) as any,
          prompt: safePrompt,
          system,
        });

        researchState.tokenUsed += usage.totalTokens ?? 0;
        researchState.completedSteps++

        return text;
      }
    } catch (error) {
      attempts++;
      lastError = error instanceof Error ? error : new Error('Unknown error');

      if (attempts < MAX_RETRY_ATTEMPTS) {
        activityTracker.add(activityType, 'warning', `Model call failed, attempt ${attempts}/${MAX_RETRY_ATTEMPTS}. Retrying...`)
      }
      await delay(RETRY_DELAY_MS * attempts)
    }
  }

  throw lastError || new Error(`Failed after ${MAX_RETRY_ATTEMPTS} attempst!`)
}