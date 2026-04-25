<script>
  import { onMount, onDestroy } from 'svelte';
  import { tasks, taskNotifications, initTaskMonitoring, getTaskStatusEmoji, formatDuration, cancelTask } from '$lib/taskStore';
  import { toast } from '@zerodevx/svelte-toast';

  let isOpen = false;
  let isLoading = true;
  let cleanupSSE;

  onMount(() => {
    console.log('🚀 Mounting TaskMonitor...');
    isLoading = true;
    cleanupSSE = initTaskMonitoring();

    // Auto-open if there are running tasks
    tasks.subscribe(currentTasks => {
      isLoading = false;
      if (currentTasks.some(t => t.status === 'running')) {
        isOpen = true;
      }
    });
  });

  onDestroy(() => {
    if (cleanupSSE) {
      cleanupSSE();
    }
  });

  function toggleMonitor() {
    isOpen = !isOpen;
  }

  async function handleCancel(taskId) {
    try {
      const result = await cancelTask(taskId);
      toast.push('Task cancelled successfully!', {
        theme: {
          '--toast-background': '#4CAF50',
          '--toast-bar-background': '#2E7D32'
        }
      });
    } catch (error) {
      toast.push(`Failed to cancel task: ${error.message}`, {
        theme: {
          '--toast-background': '#F44336',
          '--toast-bar-background': '#C62828'
        }
      });
    }
  }

  function getStatusColor(status) {
    const colors = {
      pending: 'border-yellow-200 bg-yellow-50',
      running: 'border-blue-200 bg-blue-50',
      completed: 'border-green-200 bg-green-50',
      failed: 'border-red-200 bg-red-50'
    };
    return colors[status?.toLowerCase()] || 'border-gray-200 bg-gray-50';
  }

  function truncateText(text, maxLength = 60) {
    if (!text) return '';
    return text.length > maxLength ? text.substring(0, maxLength) + '...' : text;
  }
</script>

<div class="fixed bottom-4 right-4 z-50">
  <!-- Task Monitor Button -->
  <button
    on:click={toggleMonitor}
    class="bg-blue-600 hover:bg-blue-700 text-white px-4 py-2 rounded-full shadow-lg flex items-center gap-2 transition-all duration-200"
    title="Background Tasks"
  >
    <svg class="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
      <path d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path>
    </svg>
    <span class="font-medium text-sm">
      {$tasks.filter(t => t.status === 'running').length} Running
    </span>
  </button>

  <!-- Task Monitor Panel -->
  {#if isOpen}
    <div class="absolute bottom-16 right-0 w-96 bg-white rounded-lg shadow-xl border overflow-hidden">
      <div class="bg-gray-50 px-4 py-3 border-b flex justify-between items-center">
        <h3 class="font-bold text-lg text-gray-800">Background Tasks</h3>
        <button
          on:click={() => isOpen = false}
          class="text-gray-400 hover:text-gray-600"
          title="Close"
        >
          <svg class="w-5 h-5" fill="currentColor" viewBox="0 0 20 20">
            <path fill-rule="evenodd" d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z" clip-rule="evenodd"></path>
          </svg>
        </button>
      </div>

      {#if isLoading}
        <div class="p-6 text-center">
          <div class="animate-spin rounded-full h-8 w-8 border-b-2 border-blue-600 mx-auto mb-3"></div>
          <p class="text-gray-600">Loading tasks...</p>
        </div>
      {:else if $tasks.length === 0}
        <div class="p-6 text-center">
          <svg class="w-12 h-12 text-gray-400 mx-auto mb-3" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="1" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z"></path>
          </svg>
          <p class="text-gray-500">No active or recent tasks</p>
        </div>
      {:else}
        <div class="divide-y divide-gray-100 max-h-96 overflow-y-auto">
          {#each $tasks as task (task.task_id)}
            <div class="p-4 {getStatusColor(task.status)}">
              <div class="flex justify-between items-start mb-2">
                <div class="flex-1 min-w-0">
                  <p class="font-medium text-gray-800 truncate" title={task.user_input}>
                    {truncateText(task.user_input)}
                  </p>
                  <p class="text-sm text-gray-500 mt-0.5">
                    <span class="font-mono text-xs">{task.task_id.slice(0, 8)}...</span>
                    • {task.status}
                    • {formatDuration(task.created_at, task.updated_at)}
                  </p>
                </div>
                <div class="flex items-center gap-2 ml-2">
                  <span class="text-xl">{getTaskStatusEmoji(task.status)}</span>
                  {#if task.status === 'pending' || task.status === 'running'}
                    <button
                      on:click|preventDefault|stopPropagation={() => handleCancel(task.task_id)}
                      class="text-red-400 hover:text-red-600 p-1"
                      title="Cancel task"
                    >
                      <svg class="w-4 h-4" fill="currentColor" viewBox="0 0 20 20">
                        <path fill-rule="evenodd" d="M4.293 4.293a1 1 0 011.414 0L10 8.586l4.293-4.293a1 1 0 111.414 1.414L11.414 10l4.293 4.293a1 1 0 01-1.414 1.414L10 11.414l-4.293 4.293a1 1 0 01-1.414-1.414L8.586 10 4.293 5.707a1 1 0 010-1.414z" clip-rule="evenodd"></path>
                      </svg>
                    </button>
                  {/if}
                </div>
              </div>
              <div class="w-full bg-gray-200 rounded-full h-2 mt-2 overflow-hidden">
                <div
                  class="bg-blue-600 h-2 rounded-full transition-all duration-300"
                  style={`width: ${task.progress * 100}%`}
                  title={`Progress: ${Math.round(task.progress * 100)}%`}
                ></div>
              </div>
              {#if task.status === 'completed' && task.result}
                <div class="mt-2 p-2 bg-green-50 rounded text-sm">
                  <p class="text-green-700 font-medium">✅ Completed</p>
                  <p class="text-green-600 truncate" title={task.result.output_file || 'Unknown'}>
                    Result: {task.result.generated_manifest?.codename || 'output'}
                  </p>
                </div>
              {:else if task.status === 'failed'}
                <div class="mt-2 p-2 bg-red-50 rounded text-sm">
                  <p class="text-red-700 font-medium">❌ Failed</p>
                  <p class="text-red-600 truncate" title={task.error}>
                    {truncateText(task.error, 40)}
                  </p>
                </div>
              {/if}
            </div>
          {/each}
        </div>
      {/if}
    </div>
  {/if}
</div>

<style>
  .task-monitor {
    transition: all 0.2s ease;
  }

  /* Custom scrollbar */
  ::-webkit-scrollbar {
    width: 6px;
  }

  ::-webkit-scrollbar-track {
    background: #f1f1f1;
  }

  ::-webkit-scrollbar-thumb {
    background: #c1c1c1;
    border-radius: 3px;
  }

  ::-webkit-scrollbar-thumb:hover {
    background: #a8a8a8;
  }
</style>