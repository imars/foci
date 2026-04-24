import { writable } from 'svelte/store';

// Task status store
// Stores the current list of async tasks and their statuses
export const tasks = writable([]);

// Task completion notifications
export const taskNotifications = writable([]);

// Initialize task monitoring by connecting to SSE endpoint
export function initTaskMonitoring() {
    console.log('🚀 Initializing task monitoring...');

    // Connect to SSE endpoint
    const eventSource = new EventSource('/api/async/tasks/sse');

    eventSource.onmessage = (event) => {
        try {
            const taskData = JSON.parse(event.data);
            console.log('📊 Task update received:', taskData);
            tasks.set(taskData);
        } catch (error) {
            console.error('❌ Error parsing task data:', error);
        }
    };

    eventSource.onerror = () => {
        console.error('❌ SSE connection failed, retrying in 5s...');
        setTimeout(initTaskMonitoring, 5000);
    };

    // Initial load of current tasks
    fetch('/api/async/tasks')
        .then(res => {
            if (!res.ok) {
                throw new Error(`HTTP error! status: ${res.status}`);
            }
            return res.json();
        })
        .then(data => {
            console.log('📋 Initial task load:', data.tasks);
            tasks.set(data.tasks);
        })
        .catch(error => {
            console.error('❌ Failed to load initial tasks:', error);
        });

    // Return cleanup function
    return () => {
        eventSource.close();
    };
}

// Helper function to get task status emoji
export function getTaskStatusEmoji(status) {
    const emojiMap = {
        pending: '⏳',
        running: '🔄',
        completed: '✅',
        failed: '❌'
    };
    return emojiMap[status?.toLowerCase()] || '⚠️';
}

// Helper function to format task duration
export function formatDuration(createdAt, updatedAt) {
    const duration = updatedAt - createdAt;
    if (duration < 60) {
        return `${Math.round(duration)}s`;
    } else if (duration < 3600) {
        return `${Math.round(duration / 60)}m`;
    } else {
        return `${Math.round(duration / 3600)}h`;
    }
}

// Helper function to cancel a task
export async function cancelTask(taskId) {
    try {
        const response = await fetch(`/api/async/tasks/${taskId}`, {
            method: 'DELETE'
        });

        if (!response.ok) {
            throw new Error(`Failed to cancel task: ${response.status}`);
        }

        const result = await response.json();
        return result;
    } catch (error) {
        console.error('❌ Failed to cancel task:', error);
        throw error;
    }
}