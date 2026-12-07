# Two slices of the same model call

IBM Granite Playground Agents, researcher.py, method _generate_research_plan. The model call is on original line 329.

## Original method

The numbers on the left are original source lines.

```text
320      async def _generate_research_plan(self) -> list[ResearchQuery]:
321          if self.research_topic is None:
322              raise ValueError("Research topic has not been set!")
323  
324          prompt = ResearchPrompts.research_plan_prompt(
325              topic=self.research_topic, context=self._context, max_queries=settings.RESEARCH_PLAN_BREADTH
326          )
327  
328          async with chat_pool.throttle():
329              response = await self.structured_chat_model.run(
330                  [UserMessage(content=prompt)],
331                  response_format=ResearchPlanSchema,
332                  max_retries=settings.MAX_RETRIES,
333              )
334              assert isinstance(response.output_structured, ResearchPlanSchema)
335              return response.output_structured.questions
```

## Input slice · prompt

Criterion line 329. The dependence graph selected original lines 320, 324, 329, 330, 331, 332.

Saved Python excerpt

```python
async def _generate_research_plan(self) -> list[ResearchQuery]:
    prompt = ResearchPrompts.research_plan_prompt(
        topic=self.research_topic, context=self._context, max_queries=settings.RESEARCH_PLAN_BREADTH
    )
    async with chat_pool.throttle():
        response = await self.structured_chat_model.run(
            [UserMessage(content=prompt)],
            response_format=ResearchPlanSchema,
            max_retries=settings.MAX_RETRIES,
        )
```

The topic enters the prompt. The earlier missing-topic check at lines 321 and 322 appears only in the full method above.

## Output slice · response

Criterion line 335. The dependence graph selected original lines 320, 329, 334, 335.

Saved Python excerpt

```python
async def _generate_research_plan(self) -> list[ResearchQuery]:
    prompt = ResearchPrompts.research_plan_prompt(
        topic=self.research_topic, context=self._context, max_queries=settings.RESEARCH_PLAN_BREADTH
    )
    async with chat_pool.throttle():
        response = await self.structured_chat_model.run(
            [UserMessage(content=prompt)],
            response_format=ResearchPlanSchema,
            max_retries=settings.MAX_RETRIES,
        )
        assert isinstance(response.output_structured, ResearchPlanSchema)
        return response.output_structured.questions
```

Line 334 checks the type of the response before line 335 returns its questions.
