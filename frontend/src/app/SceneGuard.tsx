import { Component, type ErrorInfo, type ReactNode } from "react";

interface Props { children: ReactNode; stage: string }
interface State { error: Error | null }

/**
 * Keeps a scene's failure inside its frame. A scene that throws while it builds (an element it
 * expected is missing for this input, say) used to unmount the whole app and leave a black page;
 * now the frame says so, the controls stay, and the next stage or the next message starts fresh
 * (the shell keys this guard like the scene, so a new scene gets a new guard).
 */
export default class SceneGuard extends Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error(`stage "${this.props.stage}" could not be drawn:`, error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div className="empty" data-testid="scene-error">
        <p>This stage could not be drawn for this message.</p>
        <p className="dim">Press → for the next stage, or type another message. ({this.state.error.message})</p>
      </div>
    );
  }
}
