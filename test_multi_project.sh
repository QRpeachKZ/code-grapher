#!/bin/bash

# Test script for multi-project search isolation

echo "=== Multi-Project Search Isolation Test ==="
echo ""

# Start the MCP server in the background
echo "Starting MCP server with code-grapher project..."
./target/release/code-grapher serve --project . > /tmp/mcp-server.log 2>&1 &
SERVER_PID=$!

# Give server time to start
sleep 2

echo "Server PID: $SERVER_PID"
echo ""

# Test function to send MCP requests
send_mcp_request() {
    local tool_name=$1
    local params=$2

    cat <<EOF | nc -U /tmp/mcp.sock 2>/dev/null || echo "Socket not available, using stdin test"
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "$tool_name",
    "arguments": $params
  }
}
EOF
}

# Test 1: List projects
echo "TEST 1: List all indexed projects"
echo "-----------------------------------"
./target/release/code-grapher projects list
echo ""

# Test 2: Search in code-grapher project (should only return Rust code)
echo "TEST 2: Search for 'parser' in code-grapher project"
echo "---------------------------------------------------"
echo "This should return only Rust results from code-grapher"
echo ""
# We'll need to use the serve command's selected project

# Test 3: Switch to avos-order-bot and search
echo "TEST 3: Would switch to avos-order-bot project and search for 'auction'"
echo "------------------------------------------------------------------------"
echo "This would return only Python results from avos-order-bot"
echo ""

# Clean up
kill $SERVER_PID 2>/dev/null
echo "Server stopped"
echo ""

echo "=== Manual Testing Instructions ==="
echo ""
echo "To manually test multi-project isolation:"
echo ""
echo "1. Start server with code-grapher:"
echo "   ./target/release/code-grapher serve --project ."
echo ""
echo "2. In Claude Desktop with MCP configured:"
echo "   - Call: code-grapher:list_projects()"
echo "   - Call: code-grapher:search_code(query='parser')"
echo "     Result: Should show Rust code from code-grapher"
echo ""
echo "3. Switch projects:"
echo "   - Call: code-grapher:select_project(project_name='avos-order-bot')"
echo ""
echo "4. Search again:"
echo "   - Call: code-grapher:search_code(query='auction')"
echo "     Result: Should show Python code from avos-order-bot ONLY"
echo ""
echo "5. Verify isolation:"
echo "   - The 'parser' search should NOT return results from avos-order-bot"
echo "   - The 'auction' search should NOT return results from code-grapher"
echo ""
echo "SUCCESS CRITERIA:"
echo "✓ All search operations respect the currently selected project"
echo "✓ No data leakage between projects"
echo "✓ Project switching works without restarting server"
