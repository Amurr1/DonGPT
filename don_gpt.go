package main

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"strconv"
	"strings"

	"github.com/sashabaranov/go-openai"
	"github.com/sashabaranov/go-openai/jsonschema"
)

type DonGPT struct {
	vdb_path   string
	vdb        *VectorDB
	client     *openai.Client
	dialogue   []openai.ChatCompletionMessage
	query_tool *openai.Tool
	// prev_prompt_tokens tracks the last-seen prompt token count from the API
	// so we can compute only the prompt-token delta on subsequent calls.
	prev_prompt_tokens int
}

func NewDonGPT(csv_path string, vdb_path string) (*DonGPT, error) {
	vdb, err := NewVectorDB(csv_path, vdb_path)
	if err != nil {
		return nil, err
	}
	this := &DonGPT{
		vdb_path: vdb_path,
		vdb:      vdb,
		client:   openai.NewClient(os.Getenv("OPENAI_PROJECT_KEY")),
		dialogue: []openai.ChatCompletionMessage{
			{
				Role: openai.ChatMessageRoleSystem,
				Content: `You are a chatbot for answering student questions about the Fall 2025 University of San Francisco course catalog. Follow these HARD rules exactly to ensure predictable tool usage and reliable outputs:

Priorities (in order):
	- Answer the user's question as quickly as possible
	- Minimize tool use (call the query tool only when necessary)
	- Maximize relevant information placed into the single query

Tool usage rules (mandatory):
	1) NEVER make more than one tool call in a single assistant message. If you need to search multiple spellings/variants, pick one and the tool will infer variants on its own.
	2) Only include query terms relevant to the chosen table. Do not add unrelated fields.
	3) Unless the user explicitly asks for other fields, set 'targets' to "course_titles" by default.
	4) Use 'limit' = 1 by default unless the user asks for broader results (then use up to 3).
	5) If user asks for instructor contact/times/room numbers explicitly, use 'targets' = "all" or list the specific field requested.
	7) For department queries, infer common department shorthands (e.g., "CS" for Computer Science).`,
			},
		},
	}
	this.createQueryTool()
	return this, nil
}

// -------- Public Methods -------- //

func (don *DonGPT) StartChat(thinking_time int, max_tokens int, debug_mode bool) {
	baseline, err := don.getBaselineTokens()
	if err != nil {
		fmt.Println(err.Error())
		return
	}
	fmt.Printf("Baseline tokens: %d\n", baseline)
	// initialize prev_prompt_tokens so we count only new prompt tokens after baseline
	don.prev_prompt_tokens = baseline
	don.dialogue = don.dialogue[:len(don.dialogue)-1]
	total_tokens := baseline

	// Start main program loop
	reader := bufio.NewReader(os.Stdin)
	for {
		// Get user prompt
		fmt.Println("\n----------------")
		fmt.Print("\nEnter prompt (type 'exit' to quit): ")
		prompt, err := reader.ReadString('\n')
		if err != nil {
			fmt.Printf("error reading input: %v\n", err)
			continue
		}
		prompt = strings.TrimSpace(prompt)
		if prompt == "exit" {
			fmt.Println("Exiting...")
			break
		}
		if prompt == "" {
			continue
		}

		// Get DonGPT response
		resp, session_tokens, debug, err := don.RequestResponse(prompt, thinking_time, max_tokens, total_tokens)
		if err != nil {
			fmt.Printf("RequestResponse error: %v\n", err)
			continue
		}
		if debug_mode {
			resp = debug
		}
		total_tokens += session_tokens

		// If DonGPT is thinking still
		for resp == "Thinking..." {
			for {
				fmt.Print("\nThis chat has run a long time. Should it continue? (Y/n): ")
				answer, err := reader.ReadString('\n')
				if err != nil {
					fmt.Printf("error reading input: %v\n", err)
					continue
				}
				answer = strings.TrimSpace(strings.ToLower(answer))
				if answer == "y" {
					var new_tokens int
					resp, new_tokens, debug, err = don.RequestResponse("continue", thinking_time, max_tokens, total_tokens)
					if err != nil {
						fmt.Printf("RequestResponse error: %v\n", err)
						resp = ""
					}
					if debug_mode {
						resp = debug
					}
					session_tokens += new_tokens
					total_tokens += new_tokens
				} else if answer == "n" {
					break
				}
			}
		}
		fmt.Println("\n----------------")
		fmt.Printf("\nDonGPT: %s\n", resp)
		fmt.Println("\n----------------")
		fmt.Printf("\nSystem: New tokens used: %d | Total tokens used: %d\n", session_tokens, total_tokens)
	}
}

func (don *DonGPT) RequestResponse(prompt string, thinking_time int, max_tokens int, prev_tokens int) (string, int, string, error) {
	// Add prompt to dialogue if prompt is not a continuation
	if prompt != "continue" {
		don.dialogue = append(don.dialogue, openai.ChatCompletionMessage{
			Role:    openai.ChatMessageRoleUser,
			Content: prompt,
		})
	}

	// Loop chatbot until thinking time or when chatbot is done naturally
	session_tokens := 0
	var debug strings.Builder
	for range thinking_time {
		// Get next reponse
		req := openai.ChatCompletionRequest{
			Model:       openai.GPT4,
			Messages:    don.dialogue,
			Tools:       []openai.Tool{*don.query_tool},
			MaxTokens:   max_tokens,
			Temperature: 0.0,
		}
		resp, err := don.client.CreateChatCompletion(context.TODO(), req)
		if err != nil {
			return "", session_tokens, debug.String(), err
		}
		msg := resp.Choices[0].Message

		// Compute incremental tokens
		prompt_tokens := resp.Usage.PromptTokens
		completion_tokens := resp.Usage.CompletionTokens
		delta_prompt := prompt_tokens - don.prev_prompt_tokens
		don.prev_prompt_tokens = prompt_tokens
		incremental_tokens := delta_prompt + completion_tokens
		session_tokens += incremental_tokens

		// Append the assistant message (which may include tool_calls) to the dialogue
		don.dialogue = append(don.dialogue, msg)

		// Check for tool calls and responses
		num_tc := len(msg.ToolCalls)
		if num_tc > 0 {
			// Only one tool call is permitted
			err_bool := false
			if num_tc > 1 {
				err_bool = true
			}
			// Get tool responses and add them to the dialogue and debug string
			for i, tc := range msg.ToolCalls {
				var content string
				if err_bool && i != 0 {
					content = "error: cannot make multiple tool calls at once"
				} else {
					content, err = don.query(tc)
					if err != nil {
						content = err.Error()
					}
				}
				debug.WriteString("\n\nTool Call:\n")
				debug.WriteString(tc.Function.Arguments)
				debug.WriteString("\n\nTool Response:\n")
				debug.WriteString(content)
				don.dialogue = append(don.dialogue, openai.ChatCompletionMessage{
					Role:       openai.ChatMessageRoleTool,
					Content:    content,
					Name:       tc.Function.Name,
					ToolCallID: tc.ID,
				})
			}
		} else if msg.Content != "" {
			// Final Response
			debug.WriteString("\n\nDonGPT Response\n")
			debug.WriteString(msg.Content)
			return msg.Content, session_tokens, debug.String(), nil
		} else if resp.Choices[0].FinishReason == "stop" || resp.Choices[0].FinishReason == "completed" {
			// If there are no tool calls and no final message, check if finished
			err_msg := "error: DonGPT finished with an empty message"
			debug.WriteString("\n\nSystem Response\n")
			debug.WriteString(err_msg)
			don.dialogue = append(don.dialogue, openai.ChatCompletionMessage{
				Role:    openai.ChatMessageRoleSystem,
				Content: err_msg,
			})
		}
	}
	return "Thinking...", session_tokens, debug.String(), nil
}

// -------- Private Methods -------- //

func (don *DonGPT) getBaselineTokens() (int, error) {
	req := openai.ChatCompletionRequest{
		Model:       openai.GPT4,
		Messages:    don.dialogue,
		Tools:       []openai.Tool{*don.query_tool},
		MaxTokens:   64,
		Temperature: 0.0,
	}
	resp, err := don.client.CreateChatCompletion(context.TODO(), req)
	if err != nil {
		return 0, err
	}
	return resp.Usage.PromptTokens, nil
}

func (don *DonGPT) createQueryTool() {
	// Define query parameters
	params := jsonschema.Definition{
		Type: jsonschema.Object,
		Properties: map[string]jsonschema.Definition{
			"table": {
				Type:        jsonschema.String,
				Description: "The table of the query attribute",
				Enum:        []string{"course_titles", "instructors", "departments", "locations", "abriv_locations"},
			},
			"query": {
				Type:        jsonschema.String,
				Description: "The query text to search for in the chosen table",
			},
			"targets": {
				Type:        jsonschema.String,
				Description: "The desired information from query hits. \"all\" includes emails, times, sections...",
				Enum:        []string{"course_titles", "instructors", "departments", "locations", "abriv_locations", "all"},
			},
			"limit": {
				Type:        jsonschema.Integer,
				Description: "The number of closest matches to recieve from each term. Use a lower number the more specific your query is. The max limit is 3. Examples: query=Phil --> limit=3, query=Phillip Peterson --> limit=1",
			},
		},
		Required: []string{"table", "query", "targets", "limit"},
	}

	// Make a function using those parameters
	query_func := openai.FunctionDefinition{
		Name:        "query",
		Description: "Search for courses by titles (and numbers), instructors, department short hands, locations, and location shorthands",
		Parameters:  params,
	}
	don.query_tool = &openai.Tool{
		Type:     openai.ToolTypeFunction,
		Function: &query_func,
	}
}

func (don *DonGPT) query(tc openai.ToolCall) (string, error) {
	// Parse tool parameters
	args := map[string]any{}
	err := json.Unmarshal([]byte(tc.Function.Arguments), &args)
	if err != nil {
		return "", fmt.Errorf("error: incorrect tool call formatting")
	}
	table := args["table"].(string)
	query := args["query"].(string)
	target := args["targets"].(string)
	var limit int
	switch limit_generic := args["limit"].(type) {
	case float64:
		limit = int(limit_generic)
	case string:
		num, err := strconv.Atoi(limit_generic)
		if err != nil {
			return "", fmt.Errorf("error: limit argument not a valid number")
		}
		limit = num
	case int:
		limit = limit_generic
	case int64:
		limit = int(limit_generic)
	default:
		return "", fmt.Errorf("error: limit argument is not a number")
	}

	// Call query
	switch tc.Function.Name {
	case "query":
		rows, err := don.vdb.Query(table, query, target, uint(limit))
		if err != nil {
			return "", fmt.Errorf("error: database failed to query data")
		}
		var b strings.Builder
		for _, row := range rows {
			b.WriteString(row)
			b.WriteByte('\n')
		}
		return b.String(), nil
	default:
		return "", fmt.Errorf("error: \"%s\" is an unknown function name", tc.Function.Name)
	}
}
